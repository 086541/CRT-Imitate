"""Compare CRT shader GPU execution using OpenGL GL_TIME_ELAPSED queries.

The local Variant C chain is rendered from its Slang sources converted to GLSL.
The external baselines use the RetroArch-distributed GLSL preset files, loaded
into a standalone ModernGL context. This intentionally measures shader-chain GPU
work without display presentation or refresh pacing; it does not claim to time
RetroArch's Vulkan renderer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
RA_SHADER_ROOT = Path(r"C:\RetroArch-Win64\shaders\shaders_glsl\crt")
DEFAULT_OUTPUT = ROOT / "reproduction" / "data" / "benchmarks" / "gl_timer_query_results.json"
DEFAULT_RESOLUTIONS = [(960, 720), (1920, 1440), (2048, 1536), (2560, 1440), (3840, 2160)]

sys.path.insert(0, str(ROOT / "reproduction" / "scripts"))
from evaluate_independent_testset import (  # noqa: E402
    QUAD_VERT,
    safe_set,
    setup_uniforms_pass0,
    slang_to_glsl_pass0,
    slang_to_glsl_pass1,
)
from gpu_timing import measure_pass_pipeline  # noqa: E402


EXTERNAL_PRESETS = {
    "CRT_Lottes_GL": "crt-lottes.glslp",
    "CRT_Guest_GL": "crt-guest-dr-venom.glslp",
    "CRT_Royale_GL": "crt-royale.glslp",
}

GLSL_VERTEX = """#version 130
in vec4 VertexCoord;
in vec4 COLOR;
in vec4 TexCoord;
uniform mat4 MVPMatrix;
out vec4 TEX0;
out vec4 COL0;
void main() {
    gl_Position = MVPMatrix * VertexCoord;
    TEX0 = TexCoord;
    COL0 = COLOR;
}
"""

GL_FRAMEBUFFER_SRGB = 0x8DB9
GL_SRGB8_ALPHA8 = 0x8C43


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strip_inline_comment(value: str) -> str:
    quoted = False
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
        elif char == "\\" and quoted:
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "#" and not quoted:
            return value[:index].rstrip()
    return value.strip()


def parse_glslp(path: Path) -> dict[str, str]:
    settings: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        clean = strip_inline_comment(line).strip()
        if not clean or "=" not in clean:
            continue
        key, value = clean.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        settings[key.strip()] = value
    return settings


def bool_setting(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def pragma_parameters(source: str) -> dict[str, float]:
    pattern = re.compile(
        r'^\s*#pragma\s+parameter\s+(\w+)\s+"(?:\\.|[^"])*"\s+'
        r'([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)',
        re.MULTILINE,
    )
    return {match.group(1): float(match.group(2)) for match in pattern.finditer(source)}


def fragment_source(source: str) -> str:
    # RetroArch's GLSL presets use these pragmas as UI metadata. The selected
    # values are supplied below as ordinary uniforms.
    source = re.sub(r"^\s*#pragma\s+parameter[^\r\n]*", "", source, flags=re.MULTILINE)
    # Some Royale files contain commented-out include examples. ModernGL's
    # source preprocessor treats those examples as includes unless removed.
    source = re.sub(r"^\s*//\s*#include[^\r\n]*", "", source, flags=re.MULTILINE)
    define_block = "\n#define FRAGMENT\n#define PARAMETER_UNIFORM\n"
    version = re.search(r"^\s*#version[^\r\n]*", source, flags=re.MULTILINE)
    if version:
        return source[:version.end()] + define_block + source[version.end():]
    return define_block + source


def setting_float(settings: dict[str, str], key: str, default: float) -> float:
    try:
        return float(settings[key])
    except (KeyError, ValueError):
        return default


def calculate_pass_sizes(
    settings: dict[str, str], pass_count: int, input_size: tuple[int, int], viewport: tuple[int, int]
) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    prev_w, prev_h = input_size
    for index in range(pass_count):
        common_type = settings.get(f"scale_type{index}")
        common_scale = setting_float(settings, f"scale{index}", 1.0)
        axis_sizes = []
        for axis, prev, view in (("x", prev_w, viewport[0]), ("y", prev_h, viewport[1])):
            scale_type = settings.get(f"scale_type_{axis}{index}", common_type)
            scale = setting_float(settings, f"scale_{axis}{index}", common_scale)
            if scale_type == "absolute":
                dimension = scale
            else:
                if scale_type is None:
                    scale_type = "viewport" if index == pass_count - 1 else "source"
                base = view if scale_type == "viewport" else prev
                dimension = base * scale
            axis_sizes.append(max(1, int(math.floor(dimension + 0.5))))
        size = (axis_sizes[0], axis_sizes[1])
        sizes.append(size)
        prev_w, prev_h = size
    return sizes


def make_texture(
    ctx: moderngl.Context,
    size: tuple[int, int],
    *,
    dtype: str = "f1",
    linear: bool = True,
    srgb: bool = False,
    repeat: bool = False,
    data: bytes | None = None,
) -> moderngl.Texture:
    kwargs = {}
    if srgb and dtype == "f1":
        kwargs["internal_format"] = GL_SRGB8_ALPHA8
    texture = ctx.texture(size, 4, data=data, dtype=dtype, **kwargs)
    texture.filter = (
        moderngl.LINEAR if linear else moderngl.NEAREST,
        moderngl.LINEAR if linear else moderngl.NEAREST,
    )
    texture.repeat_x = repeat
    texture.repeat_y = repeat
    return texture


def set_texture_sampling(texture: moderngl.Texture, linear: bool, mipmap: bool = False) -> None:
    if mipmap:
        min_filter = moderngl.LINEAR_MIPMAP_LINEAR if linear else moderngl.NEAREST_MIPMAP_NEAREST
    else:
        min_filter = moderngl.LINEAR if linear else moderngl.NEAREST
    mag_filter = moderngl.LINEAR if linear else moderngl.NEAREST
    texture.filter = (min_filter, mag_filter)


def uniform_set(program: moderngl.Program, name: str, value) -> bool:
    try:
        program[name].value = value
        return True
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def set_size_uniform(program: moderngl.Program, name: str, size: tuple[int, int]) -> None:
    try:
        uniform = program[name]
        dimension = int(getattr(uniform, "dimension", 2))
        width, height = size
        values = (float(width), float(height), 1.0 / width, 1.0 / height)
        if dimension <= 1:
            return
        uniform.value = values[:dimension]
    except (KeyError, TypeError, ValueError, AttributeError):
        pass


def sampler_names(source: str) -> list[str]:
    pattern = re.compile(r"\buniform\s+(?:(?:\w+)\s+)*sampler\w+\s+(\w+)", re.IGNORECASE)
    return list(dict.fromkeys(pattern.findall(source)))


def uniform_mvp(program: moderngl.Program) -> None:
    uniform_set(program, "MVPMatrix", tuple(np.eye(4, dtype="f4").T.reshape(-1)))


def load_lut_textures(ctx: moderngl.Context, settings: dict[str, str], preset: Path):
    names = [name for name in settings.get("textures", "").split(";") if name]
    textures: dict[str, moderngl.Texture] = {}
    source_files: dict[str, Path] = {}
    for name in names:
        relative = settings.get(name)
        if not relative:
            continue
        path = (preset.parent / relative).resolve()
        image = Image.open(path).convert("RGBA")
        linear = bool_setting(settings.get(f"{name}_linear"), True)
        mipmap = bool_setting(settings.get(f"{name}_mipmap"), False)
        repeat = settings.get(f"{name}_wrap_mode", "").lower() == "repeat"
        texture = make_texture(ctx, image.size, linear=linear, repeat=repeat, data=image.tobytes())
        if mipmap:
            texture.build_mipmaps()
            set_texture_sampling(texture, linear, mipmap=True)
        textures[name.lower()] = texture
        source_files[name] = path
    return textures, source_files


class GLSLPipeline:
    def __init__(self, ctx: moderngl.Context, preset: Path, source_size: tuple[int, int], viewport: tuple[int, int]):
        self.ctx = ctx
        self.preset = preset.resolve()
        self.settings = parse_glslp(self.preset)
        self.pass_count = int(self.settings.get("shaders", "1"))
        self.source_size = source_size
        self.viewport = viewport
        self.pass_paths: list[Path] = []
        self.sources: list[str] = []
        self.parameters: list[dict[str, float]] = []
        self.programs: list[moderngl.Program] = []
        self.vaos: list[moderngl.VertexArray] = []
        self.textures: list[moderngl.Texture] = []
        self.framebuffers: list[moderngl.Framebuffer] = []
        self.output_sizes = calculate_pass_sizes(self.settings, self.pass_count, source_size, viewport)
        self.luts, self.lut_paths = load_lut_textures(ctx, self.settings, self.preset)
        self.textures.extend(self.luts.values())
        self.alias_outputs: dict[str, int] = {}

        quad = np.array(
            [
                [-1, -1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1],
                [1, -1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1],
                [-1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1],
                [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1],
            ],
            dtype="f4",
        )
        vertex_attributes = {
            "VertexCoord": np.ascontiguousarray(quad[:, 0:4]),
            "COLOR": np.ascontiguousarray(quad[:, 4:8]),
            "TexCoord": np.ascontiguousarray(quad[:, 8:12]),
        }
        self.attribute_buffers = {
            name: ctx.buffer(values.tobytes())
            for name, values in vertex_attributes.items()
        }

        try:
            for index in range(self.pass_count):
                shader_path = (self.preset.parent / self.settings[f"shader{index}"]).resolve()
                self.pass_paths.append(shader_path)
                source = shader_path.read_text(encoding="utf-8", errors="replace")
                self.sources.append(source)
                self.parameters.append(pragma_parameters(source))
                program = ctx.program(vertex_shader=GLSL_VERTEX, fragment_shader=fragment_source(source))
                active_attributes = [
                    name for name in ("VertexCoord", "COLOR", "TexCoord") if name in program
                ]
                if not active_attributes:
                    raise RuntimeError(f"Shader pass {index} has no active quad vertex attributes")
                vao = ctx.vertex_array(
                    program,
                    [
                        (self.attribute_buffers[name], "4f", name)
                        for name in active_attributes
                    ],
                )
                self.programs.append(program)
                self.vaos.append(vao)

                width, height = self.output_sizes[index]
                dtype = "f2" if bool_setting(self.settings.get(f"float_framebuffer{index}"), False) else "f1"
                linear = bool_setting(self.settings.get(f"filter_linear{index}"), True)
                srgb = bool_setting(self.settings.get(f"srgb_framebuffer{index}"), False)
                wrap = self.settings.get(f"texture_wrap_mode{index}", "").lower()
                texture = make_texture(
                    ctx,
                    (width, height),
                    dtype=dtype,
                    linear=True,
                    srgb=srgb,
                    repeat=wrap == "repeat",
                )
                self.textures.append(texture)
                self.framebuffers.append(ctx.framebuffer(color_attachments=[texture]))

                alias = self.settings.get(f"alias{index}")
                if alias:
                    self.alias_outputs[alias.lower()] = index
        except Exception:
            self.release()
            raise

        self.input_data = np.full((source_size[1], source_size[0], 4), 128, dtype=np.uint8)
        self.input_texture = make_texture(
            ctx,
            source_size,
            linear=bool_setting(self.settings.get("filter_linear0"), False),
            data=self.input_data.tobytes(),
        )
        self.textures.append(self.input_texture)

        self.size_by_name: dict[str, tuple[int, int]] = {
            "originalsize": source_size,
            "videosize": source_size,
            "sourcesize": source_size,
        }
        for index, size in enumerate(self.output_sizes):
            self.size_by_name[f"passprev{index + 1}size"] = self.output_sizes[max(0, index - 1)]
            self.size_by_name[f"passprev{index + 1}texturesize"] = self.output_sizes[max(0, index - 1)]
            self.size_by_name[f"pass{index}size"] = size

    def _texture_for_sampler(self, name: str, pass_index: int, previous: moderngl.Texture) -> moderngl.Texture:
        normalized = name.lower()
        if normalized == "texture":
            return previous
        if normalized in self.luts:
            return self.luts[normalized]
        if normalized.endswith("texture"):
            alias_name = normalized[: -len("texture")]
            if alias_name in self.alias_outputs:
                return self.textures[self._target_texture_index(self.alias_outputs[alias_name])]
            match = re.match(r"passprev(\d+)texture$", normalized)
            if match:
                previous_index = pass_index - int(match.group(1))
                if previous_index >= 0:
                    return self.textures[self._target_texture_index(previous_index)]
            # Guest's Prev{N}Texture inputs represent static-frame history in
            # this steady-state test. The synthetic input is constant, so all
            # history slots have the same data after warm-up.
            if normalized.startswith("prev"):
                return self.input_texture
        return previous

    def _target_texture_index(self, pass_index: int) -> int:
        # LUT textures occupy the first entries in self.textures.
        return len(self.luts) + pass_index

    def render(self, frame_index: int, measure_draw=None) -> None:
        previous = self.input_texture
        previous_size = self.source_size
        alias_texture_map = {}
        for index, (program, vao, framebuffer) in enumerate(zip(self.programs, self.vaos, self.framebuffers)):
            output_size = self.output_sizes[index]
            framebuffer.use()
            self.ctx.viewport = (0, 0, output_size[0], output_size[1])
            srgb = bool_setting(self.settings.get(f"srgb_framebuffer{index}"), False)
            if srgb:
                self.ctx.enable_direct(GL_FRAMEBUFFER_SRGB)
            else:
                self.ctx.disable_direct(GL_FRAMEBUFFER_SRGB)

            uniform_mvp(program)
            uniform_set(program, "FrameCount", frame_index)
            uniform_set(program, "FrameDirection", 1)
            uniform_set(program, "FrameTime", 16667)
            uniform_set(program, "FrameTimeDelta", 1.0 / 60.0)
            uniform_set(program, "Time", frame_index / 60.0)
            for name, value in self.parameters[index].items():
                uniform_set(program, name, value)

            for name, size in (
                ("InputSize", previous_size),
                ("TextureSize", previous_size),
                ("OriginalSize", self.source_size),
                ("VideoSize", self.source_size),
                ("OutputSize", output_size),
                ("SourceSize", self.source_size),
            ):
                set_size_uniform(program, name, size)

            samplers = sampler_names(self.sources[index])
            linear_input = bool_setting(self.settings.get(f"filter_linear{index}"), True)
            mipmap_input = bool_setting(self.settings.get(f"mipmap_input{index}"), False)
            for unit, name in enumerate(samplers):
                texture = self._texture_for_sampler(name, index, previous)
                lut_name = name.lower()
                if lut_name in self.luts:
                    original_name = next(key for key in self.lut_paths if key.lower() == lut_name)
                    lut_linear = bool_setting(self.settings.get(f"{original_name}_linear"), True)
                    lut_mipmap = bool_setting(self.settings.get(f"{original_name}_mipmap"), False)
                    set_texture_sampling(texture, lut_linear, lut_mipmap)
                else:
                    set_texture_sampling(texture, linear_input, mipmap_input)
                uniform_set(program, name, unit)
                texture.use(location=unit)

            def render_pass():
                vao.render(moderngl.TRIANGLE_STRIP)
                if bool_setting(self.settings.get(f"mipmap_input{index + 1}"), False):
                    self.textures[self._target_texture_index(index)].build_mipmaps()

            if measure_draw is None:
                render_pass()
            else:
                measure_draw(index, render_pass)
            self.ctx.disable_direct(GL_FRAMEBUFFER_SRGB)
            alias = self.settings.get(f"alias{index}")
            if alias:
                alias_texture_map[f"{alias.lower()}texture"] = self.textures[self._target_texture_index(index)]
            previous = self.textures[self._target_texture_index(index)]
            previous_size = output_size


    def release(self) -> None:
        for framebuffer in getattr(self, "framebuffers", []):
            try:
                framebuffer.release()
            except Exception:
                pass
        for vao in getattr(self, "vaos", []):
            try:
                vao.release()
            except Exception:
                pass
        for program in getattr(self, "programs", []):
            try:
                program.release()
            except Exception:
                pass
        for texture in getattr(self, "textures", []):
            try:
                texture.release()
            except Exception:
                pass
        for buffer in getattr(self, "attribute_buffers", {}).values():
            try:
                buffer.release()
            except Exception:
                pass


def query_pipeline_samples(ctx: moderngl.Context, render_frame, pass_names, warmup: int, frames: int, query_batch_size: int = 10):
    return measure_pass_pipeline(
        ctx,
        render_frame,
        pass_names,
        warmup_frames=warmup,
        measured_frames=frames,
        query_batch_frames=query_batch_size,
    )


def stats(samples: list[float], frames_per_batch: int) -> dict:
    values = np.asarray(samples, dtype=np.float64)
    sorted_values = np.sort(values)
    trim_count = int(len(sorted_values) * 0.05)
    trimmed = sorted_values[trim_count : len(sorted_values) - trim_count] if trim_count else sorted_values
    p95 = float(np.percentile(values, 95))
    batch_means = [
        float(np.mean(values[start : start + frames_per_batch]))
        for start in range(0, len(values), frames_per_batch)
    ]
    median = float(np.median(values))
    mean = float(np.mean(values))
    return {
        "sample_count": int(len(values)),
        "mean_ms": mean,
        "std_ms": float(np.std(values)),
        "median_ms": median,
        "p95_ms": p95,
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "trimmed_mean_5pct_ms": float(np.mean(trimmed)),
        "samples_over_2x_p95": int(np.count_nonzero(values > 2.0 * p95)),
        "batch_means_ms": batch_means,
        "mean_equivalent_gpu_fps": float(1000.0 / mean),
        "median_equivalent_gpu_fps": float(1000.0 / median),
    }


def run_variant_c(ctx: moderngl.Context, viewport: tuple[int, int], warmup: int, frames: int, query_batch_size: int):
    source_w, source_h = 320, 240
    intermediate_w, intermediate_h = 640, 960
    output_w, output_h = viewport
    shader_dir = ROOT / "shaders"
    source0 = (shader_dir / "crt-hierarchical-downsample-pass0.slang").read_text(encoding="utf-8")
    source1 = (shader_dir / "crt-hierarchical-downsample-pass1.slang").read_text(encoding="utf-8")
    program0 = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass0(source0))
    program1 = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass1(source1))
    quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
    vbo = ctx.buffer(quad.tobytes())
    vao0 = ctx.vertex_array(program0, [(vbo, "2f", "in_pos")])
    vao1 = ctx.vertex_array(program1, [(vbo, "2f", "in_pos")])

    pixels = np.full((source_h, source_w, 4), 128, dtype=np.uint8)
    input_texture = ctx.texture((source_w, source_h), 4, pixels.tobytes())
    intermediate = ctx.texture((intermediate_w, intermediate_h), 4, dtype="f2")
    intermediate.filter = (moderngl.LINEAR, moderngl.LINEAR)
    output = ctx.texture((output_w, output_h), 4, dtype="f1")
    fbo0 = ctx.framebuffer(color_attachments=[intermediate])
    fbo1 = ctx.framebuffer(color_attachments=[output])

    safe_set(program0, "Source", 0)
    safe_set(program0, "OriginalHistory1", 0)
    safe_set(program0, "BeamPassFeedback", 0)
    setup_uniforms_pass0(program0, source_w, source_h)
    for name, value in {
        "Source": 0,
        "BRIGHTNESS": 1.00,
        "BACKLIGHT_MATCH": 0.00,
        "MASK_BLOOM": 0.70,
        "HALATION": 0.005,
        "MICRO_GLOW": 0.28,
        "SUBPIXEL_CROSSTALK": 0.00,
        "EXPOSURE": 1.00,
        "GAMMA_OUT": 2.20,
        "VIEW_DISTANCE_M": 2.00,
        "SCREEN_WIDTH_M": 0.589,
        "SourceSize": (intermediate_w, intermediate_h, 1 / intermediate_w, 1 / intermediate_h),
        "OriginalSize": (source_w, source_h, 1 / source_w, 1 / source_h),
        "OutputSize": (output_w, output_h, 1 / output_w, 1 / output_h),
    }.items():
        safe_set(program1, name, value)

    def render(_frame_index: int, measure_draw=None):
        fbo0.use()
        ctx.viewport = (0, 0, intermediate_w, intermediate_h)
        input_texture.use(0)
        if measure_draw is None:
            vao0.render(moderngl.TRIANGLE_STRIP)
        else:
            measure_draw(0, lambda: vao0.render(moderngl.TRIANGLE_STRIP))
        fbo1.use()
        ctx.viewport = (0, 0, output_w, output_h)
        intermediate.use(0)
        if measure_draw is None:
            vao1.render(moderngl.TRIANGLE_STRIP)
        else:
            measure_draw(1, lambda: vao1.render(moderngl.TRIANGLE_STRIP))

    try:
        samples = query_pipeline_samples(ctx, render, ["pass0", "pass1"], warmup, frames, query_batch_size)
    finally:
        fbo0.release()
        fbo1.release()
        vao0.release()
        vao1.release()
        program0.release()
        program1.release()
        vbo.release()
        input_texture.release()
        intermediate.release()
        output.release()
    return samples


def parse_resolution(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)x(\d+)", value.lower())
    if not match:
        raise argparse.ArgumentTypeError("resolution must use WIDTHxHEIGHT, for example 960x720")
    return int(match.group(1)), int(match.group(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--frames-per-batch", type=int, default=100)
    parser.add_argument(
        "--query-batch-frames", "--query-batch-size",
        dest="query_batch_size",
        type=int,
        default=10,
        help="Measured frames queued before query readback",
    )
    parser.add_argument("--order-offset", type=int, default=0, help="Rotate shader order to reduce fixed order bias")
    parser.add_argument("--resolution", type=parse_resolution, action="append", dest="resolutions")
    parser.add_argument("--retroarch-shader-root", type=Path, default=RA_SHADER_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--only", action="append", choices=["Variant_C", *EXTERNAL_PRESETS.keys()])
    args = parser.parse_args()
    resolutions = args.resolutions or DEFAULT_RESOLUTIONS
    selected = args.only or ["Variant_C", *EXTERNAL_PRESETS.keys()]
    if args.query_batch_size <= 0:
        parser.error("--query-batch-size must be positive")

    ctx = moderngl.create_context(standalone=True)
    renderer = ctx.info.get("GL_RENDERER", "Unknown")
    vendor = ctx.info.get("GL_VENDOR", "Unknown")
    version = ctx.info.get("GL_VERSION", "Unknown")
    print(f"OpenGL renderer: {renderer} | {vendor} | {version}")
    print(f"Per-pass GL_TIME_ELAPSED queries; warmup={args.warmup}, measured={args.frames}, readback every {args.query_batch_size} frames")
    print("Each pass draw has its own query; frame GPU time is the sum of that frame's pass queries. Presentation is excluded.")

    results = {}
    run_orders = {}
    input_size = (320, 240)
    source_pixel_data = np.full((input_size[1], input_size[0], 4), 128, dtype=np.uint8)
    input_sha256 = hashlib.sha256(source_pixel_data.tobytes()).hexdigest()

    for resolution_index, (width, height) in enumerate(resolutions):
        resolution_key = f"{width}x{height}"
        results[resolution_key] = {}
        run_order = list(selected)
        # Rotate order at each resolution so the same shader does not always
        # benefit from the earliest or latest GPU clock state.
        if len(run_order) > 1:
            offset = (resolution_index + args.order_offset) % len(run_order)
            run_order = run_order[offset:] + run_order[:offset]
        run_orders[resolution_key] = run_order
        for variant in run_order:
            print(f"[{resolution_key}] {variant} ...", flush=True)
            start = time.perf_counter()
            measurement = None
            measure_error = None
            pass_names = []
            srgb_passes = []
            if variant == "Variant_C":
                pass_names = ["pass0", "pass1"]
                try:
                    measurement = run_variant_c(ctx, (width, height), args.warmup, args.frames, args.query_batch_size)
                except Exception as exc:
                    measure_error = f"{type(exc).__name__}: {exc}"
                variant_c_files = [
                    ROOT / "shaders" / "crt-hierarchical-downsample-pass0.slang",
                    ROOT / "shaders" / "crt-hierarchical-downsample-pass1.slang",
                ]
                details = {
                    "pipeline": "local Variant C two-pass Slang-to-GLSL",
                    "shader_paths": [str(path) for path in variant_c_files],
                    "shader_sha256": {str(path): sha256_file(path) for path in variant_c_files},
                }
            else:
                preset_path = (args.retroarch_shader_root / EXTERNAL_PRESETS[variant]).resolve()
                pipeline = GLSLPipeline(ctx, preset_path, input_size, (width, height))
                pass_names = [f"pass{index}" for index in range(pipeline.pass_count)]
                srgb_passes = [
                    index for index in range(pipeline.pass_count)
                    if bool_setting(pipeline.settings.get(f"srgb_framebuffer{index}"), False)
                ]
                try:
                    measurement = query_pipeline_samples(
                        ctx, pipeline.render, pass_names, args.warmup, args.frames, args.query_batch_size
                    )
                except Exception as exc:
                    measure_error = f"{type(exc).__name__}: {exc}"
                try:
                    details = {
                        "pipeline": "RetroArch-distributed GLSL preset loaded in standalone ModernGL",
                        "preset_path": str(preset_path),
                        "preset_sha256": sha256_file(preset_path),
                        "shader_pass_count": pipeline.pass_count,
                        "shader_paths": [str(path) for path in pipeline.pass_paths],
                        "shader_sha256": {str(path): sha256_file(path) for path in pipeline.pass_paths},
                        "preset_texture_paths": {name: str(path) for name, path in pipeline.lut_paths.items()},
                        "preset_texture_sha256": {name: sha256_file(path) for name, path in pipeline.lut_paths.items()},
                        "pass_output_sizes": [list(size) for size in pipeline.output_sizes],
                        "srgb_pass_indices": srgb_passes,
                        "parameter_policy": "GLSL #pragma parameter default values; no preset overrides",
                    }
                finally:
                    pipeline.release()

            invalid_reasons = []
            if measure_error:
                invalid_reasons.append(measure_error)
            if invalid_reasons or measurement is None:
                diagnostic_measurement = None
                if measurement is not None:
                    diagnostic_measurement = {
                        key: value for key, value in measurement.items() if key != "pipeline_total_ms"
                    }
                result = {
                    "measurement_status": "invalid",
                    "invalid_reasons": invalid_reasons or ["No timer query samples were produced"],
                    "query_diagnostics_only": diagnostic_measurement,
                    **details,
                }
                results[resolution_key][variant] = result
                print(f"  INVALID: {'; '.join(result['invalid_reasons'])}; {time.perf_counter() - start:.1f}s")
                continue

            pass_samples = measurement["per_pass_ms"]
            samples = measurement["pipeline_total_ms"]
            summary = stats(samples, args.frames_per_batch)
            result = {
                "measurement_status": "valid",
                "statistics": summary,
                "per_pass_statistics": {name: stats(values, args.frames_per_batch) for name, values in pass_samples.items()},
                "raw_samples_ms": samples,
                "raw_per_pass_samples_ms": pass_samples,
                "query_batch_frames": measurement["query_batch_frames"],
                "query_batch_count": measurement["query_batch_count"],
                "query_pool_prime_frames": measurement["query_pool_prime_frames"],
                **details,
            }
            results[resolution_key][variant] = result
            print(f"  mean={summary['mean_ms']:.4f} ms; median={summary['median_ms']:.4f}; p95={summary['p95_ms']:.4f}; {time.perf_counter() - start:.1f}s")

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "hardware": {"renderer": renderer, "vendor": vendor, "gl_version": version},
        "protocol": {
            "query_type": "one OpenGL GL_TIME_ELAPSED query per pass draw",
            "measurement_boundary": "each pass draw is queried independently; per-frame pipeline time is the sum of its pass query results",
            "warmup_frames": args.warmup,
            "measured_frames_per_run": args.frames,
            "input_resolution": list(input_size),
            "input_rgba8_sha256": input_sha256,
            "input_pixels": "constant RGBA=(128,128,128,128)",
            "readback": "ctx.finish and query resolution after each bounded group of measured frames; no per-frame CPU/GPU wait",
            "query_batch_frames": args.query_batch_size,
            "query_pool_priming": "Every pooled query object is exercised and resolved once before measured frames; priming draws are excluded from statistics",
            "aggregation": "pass query samples are paired by measured frame index before summation",
            "srgb_query_isolation": "Framebuffer sRGB state is set before each pass query; no sRGB state changes occur inside a timed draw query",
            "shader_order_offset": args.order_offset,
            "run_order_by_resolution": run_orders,
            "presentation": "no window swap or display presentation inside measured query",
            "external_baseline_scope": "GLSL .glslp shaders execute in a standalone ModernGL OpenGL context, not RetroArch Vulkan",
            "known_version_note": "The installed CRT Guest GLSL preset declares 11 shader passes; do not equate it with the RetroArch Vulkan .slangp pass count.",
        },
        "measurements": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
