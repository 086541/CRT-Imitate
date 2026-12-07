"""Batched, per-pass OpenGL GPU timer-query helpers."""

from __future__ import annotations

import math
from typing import Callable, Sequence


def _release_query_groups(query_groups):
    for queries in query_groups.values():
        for query in queries:
            release = getattr(query, "release", None)
            if release is not None:
                try:
                    release()
                except Exception:
                    pass
        queries.clear()


def resolve_timer_queries(ctx, query_groups, expected_count: int | None = None):
    """Resolve one bounded batch of elapsed-time queries.

    Callers should enqueue no more than a small group of frames before calling
    this function. There is one GPU/CPU synchronization point per group, never
    one per query or frame. The supplied query lists are consumed on success or
    failure.
    """
    if not query_groups:
        return {}

    try:
        ctx.finish()
        resolved = {}
        for name, queries in query_groups.items():
            if expected_count is not None and len(queries) != expected_count:
                raise RuntimeError(
                    f"Timer query group {name!r} returned {len(queries)} queries; "
                    f"expected {expected_count}"
                )
            samples = [query.elapsed * 1e-6 for query in queries]
            invalid = [value for value in samples if not math.isfinite(value) or value <= 0.0]
            if invalid:
                raise RuntimeError(
                    f"Timer query group {name!r} returned {len(invalid)}/{len(samples)} "
                    "non-positive or non-finite samples"
                )
            resolved[name] = samples
        return resolved
    finally:
        _release_query_groups(query_groups)


def measure_pass_pipeline(
    ctx,
    render_frame: Callable[[int, Callable | None], None],
    pass_names: Sequence[str],
    warmup_frames: int,
    measured_frames: int,
    query_batch_frames: int = 10,
):
    """Measure each draw separately and sum pass times frame by frame.

    ``render_frame(frame_index, measure_draw)`` must issue the complete pass
    chain in order. It calls ``measure_draw(pass_index, draw_callable)`` around
    each pass's GPU work; framebuffer, sRGB, uniform and texture state should
    be set before invoking it. Passing ``None`` during warmup performs ordinary
    unmeasured draws.

    Every query object is first exercised by one discarded draw. The function
    then resolves queries after every ``query_batch_frames`` measured frames
    and returns pass samples plus per-frame sums. It never interprets the sum
    as host presentation time.
    """
    if not pass_names:
        raise ValueError("pass_names must contain at least one pass")
    if len(set(pass_names)) != len(pass_names):
        raise ValueError("pass_names must be unique")
    if warmup_frames < 0 or measured_frames <= 0 or query_batch_frames <= 0:
        raise ValueError("warmup_frames must be non-negative; measured and batch frames must be positive")

    for frame_index in range(warmup_frames):
        render_frame(frame_index, None)
    ctx.finish()

    per_pass = {name: [] for name in pass_names}
    frame_totals = []
    batch_count = 0
    # ModernGL Query has no public release() method. Reuse a bounded pool
    # after readback instead of allocating a new GPU query for every draw.
    query_pool = {
        name: [ctx.query(samples=False, time=True) for _ in range(min(query_batch_frames, measured_frames))]
        for name in pass_names
    }

    # Prime every pooled query object with a real draw before collecting data.
    # Some drivers report a large first-use elapsed value for an otherwise
    # steady draw, so the first use of each object must be excluded uniformly.
    prime_frame_count = min(query_batch_frames, measured_frames)
    prime_groups = {name: [] for name in pass_names}
    try:
        for frame_offset in range(prime_frame_count):
            frame_index = warmup_frames + frame_offset

            def prime_draw(pass_index: int, draw: Callable[[], None]):
                if not 0 <= pass_index < len(pass_names):
                    raise RuntimeError(f"render_frame used invalid pass index {pass_index}")
                query = query_pool[pass_names[pass_index]][frame_offset]
                try:
                    with query:
                        draw()
                except Exception:
                    _release_query_groups({"active": [query]})
                    raise
                prime_groups[pass_names[pass_index]].append(query)

            render_frame(frame_index, prime_draw)
        resolve_timer_queries(ctx, prime_groups, expected_count=prime_frame_count)
    except Exception:
        _release_query_groups(prime_groups)
        raise

    for batch_start in range(0, measured_frames, query_batch_frames):
        batch_size = min(query_batch_frames, measured_frames - batch_start)
        query_groups = {name: [] for name in pass_names}

        try:
            for frame_offset in range(batch_size):
                frame_index = warmup_frames + prime_frame_count + batch_start + frame_offset

                def measure_draw(pass_index: int, draw: Callable[[], None]):
                    if not 0 <= pass_index < len(pass_names):
                        raise RuntimeError(f"render_frame used invalid pass index {pass_index}")
                    query = query_pool[pass_names[pass_index]][frame_offset]
                    try:
                        with query:
                            draw()
                    except Exception:
                        _release_query_groups({"active": [query]})
                        raise
                    query_groups[pass_names[pass_index]].append(query)

                render_frame(frame_index, measure_draw)
        except Exception:
            _release_query_groups(query_groups)
            raise

        resolved = resolve_timer_queries(ctx, query_groups, expected_count=batch_size)
        batch_pass_values = []
        for name in pass_names:
            values = resolved[name]
            per_pass[name].extend(values)
            batch_pass_values.append(values)

        for frame_offset in range(batch_size):
            frame_totals.append(sum(values[frame_offset] for values in batch_pass_values))
        batch_count += 1

    if len(frame_totals) != measured_frames or any(len(values) != measured_frames for values in per_pass.values()):
        raise RuntimeError("Measured query sample count does not match the requested frame count")

    return {
        "per_pass_ms": per_pass,
        "pipeline_total_ms": frame_totals,
        "query_batch_frames": query_batch_frames,
        "query_batch_count": batch_count,
        "query_pool_prime_frames": prime_frame_count,
        "sample_count": measured_frames,
    }
