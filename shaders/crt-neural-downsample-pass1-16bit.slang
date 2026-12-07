#version 450

/**
 * CRT-Imitate: Screen-Space Physical Optical Field Composite Pass (Pass 1)
 *
 * Runs at native viewport resolution (1080p, 1440p, 4K).
 * Upsamples the Pass 0 downsampled 16-bit neural beam via hardware linear interpolation,
 * and composites the high-frequency physical aperture grille, halation, and tonemapping.
 * Zero MLP forward passes in this stage.
 */

#pragma parameter BRIGHTNESS "Relative Luminance" 1.00 0.50 2.00 0.05
#pragma parameter BACKLIGHT_MATCH "LCD Backlight Uniformity Boost (keep 0 for CRT)" 0.00 0.00 1.00 0.05
#pragma parameter MASK_BLOOM "Mask High-Luma Saturation Fade" 0.70 0.00 1.00 0.05
#pragma parameter HALATION "Leaded Glass Halation" 0.005 0.0 0.30 0.005
#pragma parameter MICRO_GLOW "Phosphor Micro-Glow Floor" 0.28 0.0 0.8 0.02
#pragma parameter SUBPIXEL_CROSSTALK "Subpixel Optical Cross-Leakage" 0.035 0.000 0.100 0.005
#pragma parameter EXPOSURE "Radiant Flux Exposure" 1.40 0.5 2.5 0.05
#pragma parameter GAMMA_OUT "CRT EOTF Gamma" 2.40 1.8 2.8 0.05
#pragma parameter VIEW_DISTANCE_M "Viewer Distance (m)" 2.0 0.5 5.0 0.05
#pragma parameter SCREEN_WIDTH_M "CRT Screen Width (m)" 0.589 0.30 1.20 0.001

layout(push_constant) uniform Push
{
    float BRIGHTNESS;
    float BACKLIGHT_MATCH;
    float MASK_BLOOM;
    float HALATION;
    float MICRO_GLOW;
    float SUBPIXEL_CROSSTALK;
    float EXPOSURE;
    float GAMMA_OUT;
    float VIEW_DISTANCE_M;
    float SCREEN_WIDTH_M;
} params;

layout(std140, set = 0, binding = 0) uniform UBO
{
    mat4 MVP;
    vec4 SourceSize;
    vec4 OriginalSize;
    vec4 OutputSize;
    uint FrameCount;
} global;

#pragma stage vertex
layout(location = 0) in vec4 Position;
layout(location = 1) in vec2 TexCoord;
layout(location = 0) out vec2 vTexCoord;

void main()
{
    gl_Position = global.MVP * Position;
    vTexCoord = TexCoord;
}

#pragma stage fragment
layout(location = 0) in vec2 vTexCoord;
layout(location = 0) out vec4 FragColor;

layout(set = 0, binding = 2) uniform sampler2D Source;

vec3 sample_glow_emitter(vec2 uv)
{
    vec3 c = max(texture(Source, uv).rgb, vec3(0.0));
    vec3 g = clamp((c - vec3(0.65)) / 0.35, vec3(0.0), vec3(1.0));
    return c * (g * g);
}

void main()
{
    // 1. 采样 Pass 0 输出的连续模拟束斑辐射度场 (硬件双线性自动平滑插值)
    vec3 beam_light = max(texture(Source, vTexCoord).rgb, vec3(0.0));
    float luma = max(0.299 * beam_light.r + 0.587 * beam_light.g + 0.114 * beam_light.b, 0.0);
    
    // 2. High-Resolution Trinitron aperture-grille phosphor stripes.
    // The display model uses a fine continuous vertical aperture grille (0.30mm pitch),
    // rather than a shadow/slot mask.
    // Keep the grille at the output sampling scale. The physical pitch is modeled
    // via continuous spatial phase to preserve subpixel triad geometry.
    // The grille modulates luminance; it must not recolor a white beam into
    // isolated RGB columns. Keep the triad-average gain near unity.
    float eff_micro_glow = mix(0.76, 0.74, params.BACKLIGHT_MATCH);
    float phase = fract(gl_FragCoord.x / 3.0);
    // Aperture grille stripe separation for high-resolution broadcast monitor (900 TVL);
    // keep the peak gain unchanged so white text remains neutral.
    float pixel_pitch = params.SCREEN_WIDTH_M / max(global.OriginalSize.x, 1.0);
    float theta_arcmin = atan(pixel_pitch / max(params.VIEW_DISTANCE_M, 0.05)) * 3437.75;
    float view_visibility = smoothstep(0.6, 1.4, theta_arcmin);
    float stripe_sigma = mix(0.24, 0.15, view_visibility);
    vec3 centers = vec3(1.0 / 6.0, 0.5, 5.0 / 6.0);
    vec3 d = min(abs(vec3(phase) - centers), 1.0 - abs(vec3(phase) - centers));
    vec3 weights = exp(-0.5 * d * d / (stripe_sigma * stripe_sigma));
    weights /= max(dot(weights, vec3(1.0)), 1e-4);
    float mask_contrast = mix(0.35, 0.80, view_visibility);
    vec3 base_mask = vec3(eff_micro_glow) + weights * ((1.48 - eff_micro_glow) * mask_contrast);
    
    float k = params.SUBPIXEL_CROSSTALK;
    vec3 mask = vec3(
        base_mask.r * (1.0 - 2.0 * k) + (base_mask.g + base_mask.b) * k,
        base_mask.g * (1.0 - 2.0 * k) + (base_mask.r + base_mask.b) * k,
        base_mask.b * (1.0 - 2.0 * k) + (base_mask.r + base_mask.b) * k
    );
    
    // 真实 CRT 荧光粉层内部光散射与开槽间隙高亮淹没 (Mask Saturation Bloom Fade)
    float mask_fade = clamp((pow(max(luma, 0.0), 1.2) * 0.80 + pow(max(luma, 0.0), 2.5) * 0.70) * (0.80 + 0.40 * params.BACKLIGHT_MATCH) * params.MASK_BLOOM, 0.0, 1.0);
    vec3 final_mask = mix(mask, vec3(1.0), mask_fade);
    
    vec3 masked_light = beam_light * final_mask;
    
    // 3. 显像管钡锶玻璃散射光晕积分 (16-Direction Isotropic Barium-Strontium Glass Halation)
    if (params.HALATION > 0.001)
    {
        // Source is the Pass 0 intermediate texture. Both axes must use its
        // reciprocal dimensions; mixing OriginalSize.x with SourceSize.y
        // makes the halo radius change with the input/output scale ratio.
        vec2 texel = global.SourceSize.zw;
        vec3 bright_center = sample_glow_emitter(vTexCoord);
        
        // 16 方向 22.5° 等角均布采样向量 (模长严格为 1.0)
        const vec2 dirs16[16] = vec2[16](
            vec2( 1.0000,  0.0000), vec2( 0.9239,  0.3827),
            vec2( 0.7071,  0.7071), vec2( 0.3827,  0.9239),
            vec2( 0.0000,  1.0000), vec2(-0.3827,  0.9239),
            vec2(-0.7071,  0.7071), vec2(-0.9239,  0.3827),
            vec2(-1.0000,  0.0000), vec2(-0.9239, -0.3827),
            vec2(-0.7071, -0.7071), vec2(-0.3827, -0.9239),
            vec2( 0.0000, -1.0000), vec2( 0.3827, -0.9239),
            vec2( 0.7071, -0.7071), vec2( 0.9239, -0.3827)
        );
        
        // 内圈核 (Tight Sub-critical Core, 半径 1.2 texel)
        vec3 tight_accum = vec3(0.0);
        for (int i = 0; i < 16; ++i)
        {
            tight_accum += sample_glow_emitter(vTexCoord + dirs16[i] * texel * 1.2);
        }
        // Both kernels are normalized to unit DC gain. This prevents the halo
        // from changing brightness merely because the sample count changes.
        vec3 tight_blur = bright_center * 0.50 + tight_accum * (0.50 / 16.0);
        
        // 外圈临界角环 (Wide TIR Ridge, 半径 2.5 texel)
        vec3 wide_accum = vec3(0.0);
        for (int i = 0; i < 16; ++i)
        {
            wide_accum += sample_glow_emitter(vTexCoord + dirs16[i] * texel * 2.5);
        }
        vec3 wide_blur = bright_center * 0.25 + wide_accum * (0.75 / 16.0);
        
        // 物理全内反射临界角差分环 (Annular Halo Ring)
        // Remove the local core so the result behaves as a broad optical
        // scatter term instead of a bright center/edge ring.
        float halo_scale = mix(0.75, 1.0, view_visibility);
        vec3 halo_scatter = max(wide_blur - bright_center * 0.25, vec3(0.0)) * halo_scale;
        // Glass/phosphor scatter is less chromatically saturated than the
        // emitting stripe. Preserve luminance while mixing the halo toward a
        // neutral component to avoid colored streaks around white highlights.
        float halo_y = dot(halo_scatter, vec3(0.299, 0.587, 0.114));
        vec3 halo_optical = mix(vec3(halo_y), halo_scatter, 0.45);
        masked_light += halo_optical * params.HALATION;
    }
    
    // 4. C^1 连续软肩色调映射与感知 Gamma 编码
    float lum_scale = params.EXPOSURE * params.BRIGHTNESS * (1.0 + 0.22 * params.BACKLIGHT_MATCH) * 1.35;
    vec3 total_emission = masked_light * lum_scale;
    float max_em = max(total_emission.r, max(total_emission.g, total_emission.b));
    const float knee = 0.88;
    float comp_max = (max_em <= knee) ? max_em : (1.0 - (1.0 - knee) * exp(-(max_em - knee) / (1.0 - knee)));
    vec3 comp_emission = (max_em > 1e-4) ? (total_emission * (comp_max / max_em)) : total_emission;
    
    vec3 final_rgb = pow(clamp(comp_emission, 0.0, 1.0), vec3(1.0 / params.GAMMA_OUT));
    FragColor = vec4(final_rgb, 1.0);
}
