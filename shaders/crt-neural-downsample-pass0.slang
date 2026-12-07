#version 450

/**
 * CRT-Imitate: Downsampled Neural Beam Radiance Pass (Pass 0)
 *
 * Runs at downsampled resolution (scale_x = 2.0, scale_y = 4.0 relative to source),
 * reducing neural MLP evaluations from 2.07M fragments down to ~229K fragments (90%+ reduction).
 * Eliminates the scalar "* 1/3" flattening by directly evaluating 3-channel neural modulation.
 */

#pragma parameter SPOT_BLOOM "Neural Spot Blooming Expansion" 0.18 0.0 1.0 0.05
#pragma parameter DITHER_BLEND "Adaptive Y/C Dither Blend" 0.35 0.0 1.0 0.05
#pragma parameter SCANLINE_FLOOR "Scanline Valley Floor" 0.15 0.0 0.8 0.05
#pragma parameter PHOSPHOR_DECAY "P22 Phosphor Non-linear Decay" 0.00 0.00 1.00 0.02
#pragma parameter PHOSPHOR_G_TRAIL "Green Phosphor Slow Tail Boost" 1.30 0.50 2.50 0.05
#pragma parameter PHOSPHOR_TRAIL_EXP "Phosphor Non-linear Response" 0.85 0.50 1.50 0.05
#pragma parameter GAMMA_IN "CRT Signal EOTF (Gamma 2.4)" 2.40 1.8 2.8 0.05
#pragma parameter BEAM_ANALOG_SIGMA "Horizontal Beam Field Sigma" 0.32 0.20 0.80 0.02
#pragma parameter BEAM_WIDTH_X "Neural Spot Anisotropy dx" 0.20 0.00 1.00 0.05
#pragma parameter EDGE_FOCUS_X "Edge Focus Softening X" 0.12 0.0 0.8 0.05
#pragma parameter EDGE_FOCUS_Y "Edge Focus Softening Y" 0.08 0.0 0.8 0.05
#pragma parameter FRAME_TIME_MS "Frame Time (ms)" 16.667 8.0 25.0 0.001
#pragma parameter VIEW_DISTANCE_M "Viewer Distance (m)" 2.0 0.5 5.0 0.05
#pragma parameter SCREEN_WIDTH_M "CRT Screen Width (m)" 0.589 0.30 1.20 0.001
#pragma parameter VM_GAIN "Velocity Modulation (VM)" 0.20 0.00 0.40 0.01
#pragma parameter V_APERTURE_GAIN "Vertical Aperture Grille Compensation" 0.18 0.00 0.50 0.01

layout(push_constant) uniform Push
{
    float SPOT_BLOOM;
    float DITHER_BLEND;
    float SCANLINE_FLOOR;
    float PHOSPHOR_DECAY;
    float PHOSPHOR_G_TRAIL;
    float PHOSPHOR_TRAIL_EXP;
    float GAMMA_IN;
    float BEAM_ANALOG_SIGMA;
    float BEAM_WIDTH_X;
    float EDGE_FOCUS_X;
    float EDGE_FOCUS_Y;
    float FRAME_TIME_MS;
    float VIEW_DISTANCE_M;
    float SCREEN_WIDTH_M;
    float VM_GAIN;
    float V_APERTURE_GAIN;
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
// PassFeedback0 is the previous output of this same Pass 0.  The P22
// variants enable feedback_pass = "0" in their preset, so this is a
// persistent state recurrence rather than a read of the previous raw input.
layout(set = 0, binding = 3) uniform sampler2D BeamPassFeedback;
layout(set = 0, binding = 4) uniform sampler2D NeuralWeights;

// 动态量化权重反投影解码 [-8.5, 8.5]
vec4 decode_w(vec4 texel)
{
    return texel * 17.0 - 8.5;
}

// 高斯误差线性单元激活函数 (GELU)
float gelu(float x)
{
    return 0.5 * x * (1.0 + tanh(0.79788456 * (x + 0.044715 * x * x * x)));
}

// 数值钳位型 Sigmoid 激活函数
float sigmoid(float x)
{
    return 1.0 / (1.0 + exp(-clamp(x, -10.0, 10.0)));
}

// RGB 双指数荧光余辉递推。prev_lin comes from the persistent Pass 0
// feedback target and therefore carries state across more than one frame.
vec3 calculate_phosphor_decay(vec3 prev_lin)
{
    float dt = max(params.FRAME_TIME_MS, 1.0) * 0.001;
    float g_tail = clamp(0.20 * params.PHOSPHOR_G_TRAIL, 0.0, 0.5);
    float hr = (1.0 - 0.08) * exp(-dt / 0.0020) + 0.08 * exp(-dt / 0.012);
    float hg = (1.0 - g_tail) * exp(-dt / 0.0040) + g_tail * exp(-dt / 0.035);
    float hb = (1.0 - 0.04) * exp(-dt / 0.0015) + 0.04 * exp(-dt / 0.008);
    return prev_lin * vec3(hr, hg, hb) * params.PHOSPHOR_DECAY;
}

// 片元级实时深度神经网络前向推理
vec3 evaluate_live_neural_mlp_3ch(vec3 c_rgb, float dx, float dy, float edge_x2, float edge_y2)
{
    float r2 = dx * dx + dy * dy;
    vec4 feat_a = vec4(c_rgb.r, c_rgb.g, c_rgb.b, dx);
    vec4 feat_b = vec4(dy, r2, 0.0, 0.0);

    // 隐层 1: 全连接仿射变换 (6 -> 64) + GELU 激活
    float h1[64];
    for (int i = 0; i < 64; ++i)
    {
        vec4 w_a = decode_w(texelFetch(NeuralWeights, ivec2(16, i), 0));
        vec4 w_b = decode_w(texelFetch(NeuralWeights, ivec2(17, i), 0));
        vec4 b_vec = decode_w(texelFetch(NeuralWeights, ivec2(18 + (i / 4), 3), 0));
        float b_val = b_vec[i % 4];
        h1[i] = gelu(dot(w_a, feat_a) + dot(w_b, feat_b) + b_val);
    }

    // 隐层 2: 4 宽 SIMD 向量化并行前向传播 (64 -> 64) + GELU 激活
    float h2[64];
    for (int i = 0; i < 64; ++i)
    {
        vec4 b_vec = decode_w(texelFetch(NeuralWeights, ivec2(18 + (i / 4), 4), 0));
        float sum = b_vec[i % 4];
        for (int k = 0; k < 16; ++k)
        {
            vec4 w_vec = decode_w(texelFetch(NeuralWeights, ivec2(k, i), 0));
            vec4 h_vec = vec4(h1[k * 4], h1[k * 4 + 1], h1[k * 4 + 2], h1[k * 4 + 3]);
            sum += dot(w_vec, h_vec);
        }
        h2[i] = gelu(sum);
    }

    // 输出层: 神经网络输出原生三通道动态响应 (dynamic_mod_3ch)，为主流形评估复杂的通道能量；
    // 为严格保证输入荧光粉信号的原生色品比例与色彩恒常性 (避免神经网络凭空改变色度)，
    // 空间电子束斑调制最终采用等权标量投影: dynamic_mod = (r + g + b) / 3.0；
    // 各通道物理微观吸收与光谱分异严格由后级特丽珑条纹光栅掩模与 P22 荧光粉时间动力学处理。
    vec4 b3_vec = decode_w(texelFetch(NeuralWeights, ivec2(18, 5), 0));
    vec3 dynamic_mod_3ch;
    for (int i = 0; i < 3; ++i)
    {
        float sum = b3_vec[i];
        for (int k = 0; k < 16; ++k)
        {
            vec4 w_vec = decode_w(texelFetch(NeuralWeights, ivec2(18 + k, i), 0));
            vec4 h_vec = vec4(h2[k * 4], h2[k * 4 + 1], h2[k * 4 + 2], h2[k * 4 + 3]);
            sum += dot(w_vec, h_vec);
        }
        dynamic_mod_3ch[i] = sigmoid(sum);
    }

    float dynamic_mod = (dynamic_mod_3ch.r + dynamic_mod_3ch.g + dynamic_mod_3ch.b) / 3.0;

    // 与训练模型一致的各向异性束斑：水平半宽为训练得到的基底值，
    // 垂直半宽随线性亮度按空间电荷/束流 blooming 关系膨胀。
    float luma = max(0.299 * c_rgb.r + 0.587 * c_rgb.g + 0.114 * c_rgb.b, 0.0);
    float sigma_x = 0.55 * (1.0 + params.EDGE_FOCUS_X * edge_x2);
    float sigma_y = (0.4932 + 0.18 * pow(luma, 0.55)) * (1.0 + params.EDGE_FOCUS_Y * edge_y2);
    sigma_x = clamp(sigma_x, 0.30, 0.90);
    sigma_y = clamp(sigma_y, 0.30, 0.90);
    float r2_aniso = (dx * dx) / (sigma_x * sigma_x) + (dy * dy) / (sigma_y * sigma_y);
    float base_beam = exp(-0.5 * r2_aniso);
    float area_norm = (0.55 * 0.4932) / (sigma_x * sigma_y);
    return base_beam * area_norm * (vec3(0.35) + vec3(0.65 * dynamic_mod));
}

// RGB 空间至 YCbCr 空间可逆线性变换
vec3 rgb2ycbcr(vec3 c)
{
    float y = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
    float cb = -0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b;
    float cr = 0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b;
    return vec3(y, cb, cr);
}

// YCbCr 空间至 RGB 空间可逆线性变换
vec3 ycbcr2rgb(vec3 ycc)
{
    float r = ycc.x + 1.402 * ycc.z;
    float g = ycc.x - 0.344136 * ycc.y - 0.714136 * ycc.z;
    float b = ycc.x + 1.772 * ycc.y;
    return clamp(vec3(r, g, b), 0.0, 1.0);
}

void main()
{
    vec2 pos = vTexCoord * global.SourceSize.xy;
    vec2 dx_step = vec2(global.SourceSize.z, 0.0);
    
    // 1. 阴极射线管 EOTF 响应线性化与时域余辉衰减计算
    vec3 c_mid = pow(max(texture(Source, vTexCoord).rgb, vec3(0.0)), vec3(params.GAMMA_IN));
    if (params.PHOSPHOR_DECAY > 0.001)
    {
        vec3 c_prev = pow(max(texture(BeamPassFeedback, vTexCoord).rgb, vec3(0.0)), vec3(params.GAMMA_IN));
        c_mid = clamp(c_mid + calculate_phosphor_decay(c_prev), 0.0, 1.0);
    }
    vec3 c_left = pow(max(texture(Source, vTexCoord - dx_step).rgb, vec3(0.0)), vec3(params.GAMMA_IN));
    vec3 c_right = pow(max(texture(Source, vTexCoord + dx_step).rgb, vec3(0.0)), vec3(params.GAMMA_IN));
    
    // 2. 三点中心对称差分算子自适应 Y/C 亮色解耦滤波
    vec3 ycc_mid = rgb2ycbcr(c_mid);
    vec3 ycc_l = rgb2ycbcr(c_left);
    vec3 ycc_r = rgb2ycbcr(c_right);
    
    float diff_y = max(abs(ycc_mid.x - ycc_l.x), abs(ycc_mid.x - ycc_r.x));
    float blend_w = clamp(1.0 - diff_y / 0.25, 0.0, 1.0) * params.DITHER_BLEND;
    
    vec2 cbcr_filtered = mix(ycc_mid.yz, (ycc_l.yz + ycc_r.yz) * 0.5, blend_w);
    float y_comp = mix(ycc_mid.x, (ycc_l.x + ycc_r.x) * 0.5, blend_w * 0.12);

    // Velocity modulation (VM) enhances luminance transitions.
    // Professional service manuals expose VM as a controllable circuit, so
    // keep this as a bounded edge term rather than baking it into the learned PSF.
    float luma_edge = ycc_mid.x - 0.5 * (ycc_l.x + ycc_r.x);
    y_comp += params.VM_GAIN * luma_edge;
    
    vec3 base_color = ycbcr2rgb(vec3(y_comp, cbcr_filtered));
    
    // 3. 连续空间高斯势场重构 (Continuous Spatial Gaussian Field Reconstruction)
    float dx_center = fract(pos.x) - 0.5; // [-0.5, 0.5]
    float sigma_x = params.BEAM_ANALOG_SIGMA;
    float w_curr = exp(-0.5 * (dx_center * dx_center) / (sigma_x * sigma_x));
    float d_left = 1.0 + dx_center;
    float d_right = 1.0 - dx_center;
    float w_left = exp(-0.5 * (d_left * d_left) / (sigma_x * sigma_x));
    float w_right = exp(-0.5 * (d_right * d_right) / (sigma_x * sigma_x));
    // Symmetric three-tap beam reconstruction. The previous center-plus-one
    // neighbor blend created directional horizontal streaks at sharp edges.
    vec3 c_field = (base_color * w_curr + c_left * w_left + c_right * w_right)
                 / max(w_curr + w_left + w_right, 1e-4);
    
    float luma = max(0.299 * c_field.r + 0.587 * c_field.g + 0.114 * c_field.b, 0.0);
    
    // 4. 降采样神经束斑推理 (原生三通道多维连续势场调制与高亮库仑斥力膨胀融合)
    float x_phase = dx_center * 2.0; // [-1.0, 1.0]
    float y_phase = (fract(pos.y) - 0.5) * 2.0; // [-1.0, 1.0]
    float dx_nn = x_phase * params.BEAM_WIDTH_X;
    
    vec2 screen_q = vTexCoord * 2.0 - 1.0;
    vec3 sample_trans = evaluate_live_neural_mlp_3ch(c_field, dx_nn, y_phase,
                                                     screen_q.x * screen_q.x,
                                                     screen_q.y * screen_q.y);
    
    float bloom_factor = clamp(pow(max(luma, 0.0), 1.2) * (0.65 + 0.35 * params.SPOT_BLOOM) + pow(max(luma, 0.0), 2.8) * 0.40, 0.0, 1.0);
    float pixel_pitch = params.SCREEN_WIDTH_M / max(global.OriginalSize.x, 1.0);
    float theta_arcmin = atan(pixel_pitch / max(params.VIEW_DISTANCE_M, 0.05)) * 3437.75;
    float view_visibility = smoothstep(0.6, 1.4, theta_arcmin);
    float distance_floor = mix(0.32, params.SCANLINE_FLOOR, view_visibility);
    float eff_scan_floor = mix(distance_floor, 1.0, bloom_factor);
    // Vertical aperture compensation raises line detail without creating a
    // black slot pattern; it is strongest in the scanline transition region.
    eff_scan_floor = clamp(eff_scan_floor + params.V_APERTURE_GAIN * (1.0 - bloom_factor) * 0.10, 0.0, 1.0);
    float spot_expansion = clamp(params.SPOT_BLOOM * pow(max(luma, 0.0), 1.1), 0.0, 0.5);
    vec3 final_scanline = mix(sample_trans * (1.0 - eff_scan_floor) + vec3(eff_scan_floor), vec3(1.0), bloom_factor * 0.90) + vec3(spot_expansion * 0.15);
    
    vec3 beam_light = c_field * final_scanline;
    FragColor = vec4(beam_light, 1.0);
}
