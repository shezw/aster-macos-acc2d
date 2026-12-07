/*
 * aster-macos-acc2d
 * Metal Shading Language 2D primitives & separable Gaussian blur | 2026-12-05
 * @link    : https://shezw.com
 * @author  : shezw
 * @email   : hello@shezw.com
 */
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float2 pos_px;
    float2 uv;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
    float2 mask_uv;
};

struct PerspVertexIn {
    float2 pos_px;
    float2 uv;
    float  w_clip;
    float  _pad;
};

struct MaskBlitVertexIn {
    float2 pos_px;
    float2 uv;
    float2 mask_uv;
};

struct ColorMatrixUniforms {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 row3;
    float4 bias;
    uint   flags; /* bit0: src_opaque, bit1: dst_opaque */
    uint3  _pad;
};

struct DrawUniforms {
    float2 inv_dst_size;  /* 1.0 / dst_w, 1.0 / dst_h */
    float2 uv_min;        /* Clamped source UV minimum */
    float2 uv_max;        /* Clamped source UV maximum */
    float4 color;         /* Straight RGBA (mask) or premul RGBA (solid) */
    float  global_alpha;  /* 0.0 .. 1.0 */
    uint   flags;         /* bit0: src_opaque, bit1: src_straight, bit2: dst_opaque_src */
    float2 _pad;
};

vertex VertexOut aster_2d_vert(const device VertexIn *verts [[buffer(0)]],
                               constant DrawUniforms &u [[buffer(1)]],
                               uint vid [[vertex_id]])
{
    VertexOut out;
    float2 p = verts[vid].pos_px * u.inv_dst_size;
    out.position = float4(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, 0.0f, 1.0f);
    out.uv = verts[vid].uv;
    out.mask_uv = float2(0.0f);
    return out;
}

vertex VertexOut aster_2d_vert_persp(const device PerspVertexIn *verts [[buffer(0)]],
                                     constant DrawUniforms &u [[buffer(1)]],
                                     uint vid [[vertex_id]])
{
    VertexOut out;
    float2 p = verts[vid].pos_px * u.inv_dst_size;
    float w = max(verts[vid].w_clip, 1e-5f);
    out.position = float4((p.x * 2.0f - 1.0f) * w, (1.0f - p.y * 2.0f) * w, 0.0f, w);
    out.uv = verts[vid].uv;
    out.mask_uv = float2(0.0f);
    return out;
}

vertex VertexOut aster_2d_vert_mask_blit(const device MaskBlitVertexIn *verts [[buffer(0)]],
                                         constant DrawUniforms &u [[buffer(1)]],
                                         uint vid [[vertex_id]])
{
    VertexOut out;
    float2 p = verts[vid].pos_px * u.inv_dst_size;
    out.position = float4(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, 0.0f, 1.0f);
    out.uv = verts[vid].uv;
    out.mask_uv = verts[vid].mask_uv;
    return out;
}

fragment float4 aster_2d_frag_solid(VertexOut in [[stage_in]],
                                    constant DrawUniforms &u [[buffer(0)]])
{
    float4 c = u.color;
    if ((u.flags & 4u) != 0u) {
        c.a = 1.0f;
    }
    return c;
}

fragment float4 aster_2d_frag_blit(VertexOut in [[stage_in]],
                                   constant DrawUniforms &u [[buffer(0)]],
                                   texture2d<float> src_tex [[texture(0)]],
                                   sampler samp [[sampler(0)]])
{
    float2 uv = clamp(in.uv, u.uv_min, u.uv_max);
    float4 c = src_tex.sample(samp, uv);
    if ((u.flags & 1u) != 0u) {
        c.a = 1.0f;
    } else if ((u.flags & 2u) != 0u) {
        c.rgb *= c.a;
    }
    c *= u.global_alpha;
    if ((u.flags & 4u) != 0u) {
        c.a = 1.0f;
    }
    return c;
}

fragment float4 aster_2d_frag_mask(VertexOut in [[stage_in]],
                                   constant DrawUniforms &u [[buffer(0)]],
                                   texture2d<float> mask_tex [[texture(0)]],
                                   sampler samp [[sampler(0)]])
{
    float2 uv = clamp(in.uv, u.uv_min, u.uv_max);
    float cov = mask_tex.sample(samp, uv).r;
    float a = u.color.a * cov;
    float4 c = float4(u.color.rgb * a, a);
    if ((u.flags & 4u) != 0u) {
        c.a = 1.0f;
    }
    return c;
}

fragment float4 aster_2d_frag_mask_blit(VertexOut in [[stage_in]],
                                        constant DrawUniforms &u [[buffer(0)]],
                                        texture2d<float> src_tex [[texture(0)]],
                                        texture2d<float> mask_tex [[texture(1)]],
                                        sampler src_samp [[sampler(0)]],
                                        sampler mask_samp [[sampler(1)]])
{
    float2 uv = clamp(in.uv, u.uv_min, u.uv_max);
    float4 c = src_tex.sample(src_samp, uv);
    if ((u.flags & 1u) != 0u) {
        c.a = 1.0f;
    } else if ((u.flags & 2u) != 0u) {
        c.rgb *= c.a;
    }
    float cov = mask_tex.sample(mask_samp, clamp(in.mask_uv, float2(0.0f), float2(1.0f))).r;
    c *= (u.global_alpha * cov);
    if ((u.flags & 4u) != 0u) {
        c.a = 1.0f;
    }
    return c;
}

fragment float4 aster_2d_frag_color_matrix(VertexOut in [[stage_in]],
                                           constant DrawUniforms &u [[buffer(0)]],
                                           constant ColorMatrixUniforms &cm [[buffer(1)]],
                                           texture2d<float> src_tex [[texture(0)]],
                                           sampler samp [[sampler(0)]])
{
    float2 uv = clamp(in.uv, u.uv_min, u.uv_max);
    float4 s = src_tex.sample(samp, uv);
    if ((cm.flags & 1u) != 0u) s.a = 1.0f;
    float4 straight = (s.a > 1e-5f) ? float4(s.rgb / s.a, s.a) : float4(0.0f);
    float4 out_s;
    out_s.r = dot(cm.row0, straight) + cm.bias.r;
    out_s.g = dot(cm.row1, straight) + cm.bias.g;
    out_s.b = dot(cm.row2, straight) + cm.bias.b;
    out_s.a = dot(cm.row3, straight) + cm.bias.a;
    out_s = clamp(out_s, 0.0f, 1.0f);
    float4 premul = float4(out_s.rgb * out_s.a, out_s.a);
    if ((cm.flags & 2u) != 0u) premul.a = 1.0f;
    return premul;
}

struct BlurUniforms {
    int2  src_origin;
    int2  src_size;
    int2  dst_origin;
    int2  dst_size;
    float sigma;
    int   radius;
    uint  flags; /* bit0: src_opaque, bit1: dst_opaque */
    uint  _pad;
};

kernel void aster_2d_blur_h(texture2d<float, access::read>  src [[texture(0)]],
                            texture2d<float, access::write> tmp [[texture(1)]],
                            constant BlurUniforms &u [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]])
{
    if (int(gid.x) >= u.src_size.x || int(gid.y) >= u.src_size.y) return;

    int r = u.radius;
    if (r <= 0 || u.sigma <= 0.001f) {
        float4 c = src.read(uint2(u.src_origin + int2(gid)));
        if ((u.flags & 1u) != 0u) c.a = 1.0f;
        tmp.write(c, gid);
        return;
    }

    float inv_2s2 = 1.0f / (2.0f * u.sigma * u.sigma);
    float4 acc = float4(0.0f);
    float wsum = 0.0f;
    int min_x = u.src_origin.x;
    int max_x = u.src_origin.x + u.src_size.x - 1;
    int sy = u.src_origin.y + int(gid.y);
    int cx = u.src_origin.x + int(gid.x);

    for (int dx = -r; dx <= r; ++dx) {
        int sx = clamp(cx + dx, min_x, max_x);
        float w = exp(-float(dx * dx) * inv_2s2);
        float4 s = src.read(uint2(sx, sy));
        if ((u.flags & 1u) != 0u) s.a = 1.0f;
        acc += s * w;
        wsum += w;
    }
    tmp.write(acc / max(wsum, 1e-6f), gid);
}

kernel void aster_2d_blur_v(texture2d<float, access::read>  tmp [[texture(0)]],
                            texture2d<float, access::write> dst [[texture(1)]],
                            constant BlurUniforms &u [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]])
{
    if (int(gid.x) >= u.dst_size.x || int(gid.y) >= u.dst_size.y) return;

    int sx = clamp(int(gid.x), 0, u.src_size.x - 1);
    int r = u.radius;
    if (r <= 0 || u.sigma <= 0.001f) {
        int sy = clamp(int(gid.y), 0, u.src_size.y - 1);
        float4 c = tmp.read(uint2(sx, sy));
        if ((u.flags & 2u) != 0u) c.a = 1.0f;
        dst.write(c, uint2(u.dst_origin + int2(gid)));
        return;
    }

    float inv_2s2 = 1.0f / (2.0f * u.sigma * u.sigma);
    float4 acc = float4(0.0f);
    float wsum = 0.0f;
    int max_y = u.src_size.y - 1;
    int cy = clamp(int(gid.y), 0, max_y);

    for (int dy = -r; dy <= r; ++dy) {
        int sy = clamp(cy + dy, 0, max_y);
        float w = exp(-float(dy * dy) * inv_2s2);
        acc += tmp.read(uint2(sx, sy)) * w;
        wsum += w;
    }
    float4 out = acc / max(wsum, 1e-6f);
    if ((u.flags & 2u) != 0u) out.a = 1.0f;
    dst.write(out, uint2(u.dst_origin + int2(gid)));
}
