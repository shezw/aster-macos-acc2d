/*
 * aster-macos-acc2d
 * Metal vs CPU pixel-consistency verification suite | 2026-12-05
 * @link    : https://shezw.com
 * @author  : shezw
 * @email   : hello@shezw.com
 */
#include "aster_macos_acc2d.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

static inline uint32_t pack_argb(uint8_t a, uint8_t r, uint8_t g, uint8_t b)
{
    return ((uint32_t)a << 24) | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
}

static inline uint32_t read_px(const Aster2DSurface *s, uint32_t x, uint32_t y)
{
    const uint8_t *row = (const uint8_t *)s->vaddr + (size_t)y * s->stride_bytes;
    return ((const uint32_t *)row)[x];
}

static inline void write_px(Aster2DSurface *s, uint32_t x, uint32_t y, uint32_t v)
{
    uint8_t *row = (uint8_t *)s->vaddr + (size_t)y * s->stride_bytes;
    ((uint32_t *)row)[x] = v;
}

static int max_channel_diff(uint32_t a, uint32_t b)
{
    int m = 0;
    for (int shift = 0; shift < 32; shift += 8) {
        int ca = (int)((a >> shift) & 0xFFu);
        int cb = (int)((b >> shift) & 0xFFu);
        int d = abs(ca - cb);
        if (d > m) m = d;
    }
    return m;
}

static uint32_t cpu_src_over_premul(uint32_t src, uint32_t dst)
{
    float sa = (float)((src >> 24) & 0xFFu) / 255.0f;
    float sr = (float)((src >> 16) & 0xFFu) / 255.0f;
    float sg = (float)((src >> 8) & 0xFFu) / 255.0f;
    float sb = (float)(src & 0xFFu) / 255.0f;

    float da = (float)((dst >> 24) & 0xFFu) / 255.0f;
    float dr = (float)((dst >> 16) & 0xFFu) / 255.0f;
    float dg = (float)((dst >> 8) & 0xFFu) / 255.0f;
    float db = (float)(dst & 0xFFu) / 255.0f;

    float inv = 1.0f - sa;
    uint8_t oa = (uint8_t)lroundf((sa + da * inv) * 255.0f);
    uint8_t or_ = (uint8_t)lroundf((sr + dr * inv) * 255.0f);
    uint8_t og = (uint8_t)lroundf((sg + dg * inv) * 255.0f);
    uint8_t ob = (uint8_t)lroundf((sb + db * inv) * 255.0f);
    return pack_argb(oa, or_, og, ob);
}

static void test_caps_and_surface_lifecycle(AsterMacosAcc2D *drv, const Aster2DAccelerator *acc)
{
    Aster2DCaps caps;
    CHECK(acc->query_caps(acc->context, &caps) == ASTER_OK, "query_caps");
    CHECK(caps.abi_version == ASTER_ACC2D_ABI_VERSION, "abi_version");
    CHECK(caps.struct_size == sizeof(Aster2DCaps), "caps struct_size");
    CHECK((caps.mem_caps & ASTER_2D_MEM_ALLOC_SURFACE) != 0u, "alloc_surface cap");
    CHECK((caps.op_caps & ASTER_2D_CAP_SOLID_FILL) != 0u, "solid fill cap");
    CHECK((caps.op_caps & ASTER_2D_CAP_BLEND_PREMUL_SRCOVER) != 0u, "premul blend cap");
    CHECK((caps.op_caps & ASTER_2D_CAP_MASK_A8_FILL) != 0u, "mask fill cap");
    CHECK((caps.op_caps & ASTER_2D_CAP_GAUSSIAN_BLUR) != 0u, "blur cap");

    Aster2DSurface s;
    CHECK(acc->alloc_surface(acc->context, 128, 64, ASTER_2D_FMT_ARGB8888_PREMUL,
                             ASTER_2D_USAGE_TARGET, &s) == ASTER_OK, "alloc_surface");
    CHECK(s.vaddr != NULL, "surface vaddr valid");
    CHECK(s.hw_handle != NULL, "surface hw_handle valid");
    CHECK(aster_macos_acc2d_surface_iosurface(&s) != NULL, "IOSurface handle exposed");
    CHECK((s.stride_bytes % 64u) == 0u, "64B stride alignment");
    CHECK(aster_macos_acc2d_live_surface_bytes(drv) >= s.size_bytes, "live bytes tracked");

    acc->free_surface(acc->context, &s);
    CHECK(aster_macos_acc2d_live_surface_bytes(drv) == 0u, "live bytes returned to 0");
}

static void test_fill_and_blend_and_clip(const Aster2DAccelerator *acc)
{
    Aster2DSurface dst;
    CHECK(acc->alloc_surface(acc->context, 64, 64, ASTER_2D_FMT_ARGB8888_PREMUL,
                             ASTER_2D_USAGE_TARGET, &dst) == ASTER_OK, "alloc dst");

    CHECK(acc->begin_batch(acc->context) == ASTER_OK, "begin_batch");

    /* 1. Opaque blue background */
    Aster2DFillOp bg = {
        .dst = &dst,
        .rect = { 0, 0, 64, 64 },
        .clip = NULL,
        .color = { 20, 60, 200, 255 },
        .blend = ASTER_2D_BLEND_SRC
    };
    CHECK(acc->fill_rect(acc->context, &bg) == ASTER_OK, "fill bg");

    /* 2. Translucent red clipped to [16..48, 16..48] */
    AsterPixelRect clip = { 16, 16, 32, 32 };
    Aster2DFillOp fg = {
        .dst = &dst,
        .rect = { 8, 8, 48, 48 },
        .clip = &clip,
        .color = { 240, 40, 20, 128 },
        .blend = ASTER_2D_BLEND_SRC_OVER_PREMUL
    };
    CHECK(acc->fill_rect(acc->context, &fg) == ASTER_OK, "fill clipped fg");
    CHECK(acc->submit_batch(acc->context) == ASTER_OK, "submit_batch");
    CHECK(acc->sync_for_cpu(acc->context, &dst, NULL) == ASTER_OK, "sync_for_cpu");

    uint32_t exp_bg = pack_argb(255, 20, 60, 200);
    /* Straight (240,40,20,128) -> premul (120,20,10,128) */
    uint32_t fg_premul = pack_argb(128, 120, 20, 10);
    uint32_t exp_blend = cpu_src_over_premul(fg_premul, exp_bg);

    CHECK(max_channel_diff(read_px(&dst, 10, 10), exp_bg) <= 1, "outside clip untouched");
    CHECK(max_channel_diff(read_px(&dst, 24, 24), exp_blend) <= 1, "inside clip blended matches CPU");
    CHECK(max_channel_diff(read_px(&dst, 50, 50), exp_bg) <= 1, "outside clip bottom-right untouched");

    acc->free_surface(acc->context, &dst);
}

static void test_blit_transform_and_global_alpha(const Aster2DAccelerator *acc)
{
    Aster2DSurface src, dst;
    CHECK(acc->alloc_surface(acc->context, 16, 16, ASTER_2D_FMT_ARGB8888_PREMUL,
                             ASTER_2D_USAGE_IMAGE, &src) == ASTER_OK, "alloc src");
    CHECK(acc->alloc_surface(acc->context, 32, 32, ASTER_2D_FMT_ARGB8888_PREMUL,
                             ASTER_2D_USAGE_TARGET, &dst) == ASTER_OK, "alloc dst");

    /* Paint 4 distinct quadrants on src via CPU: TL=red, TR=green, BL=blue, BR=white */
    for (uint32_t y = 0; y < 16; ++y) {
        for (uint32_t x = 0; x < 16; ++x) {
            uint32_t c = (y < 8)
                ? ((x < 8) ? pack_argb(255, 255, 0, 0) : pack_argb(255, 0, 255, 0))
                : ((x < 8) ? pack_argb(255, 0, 0, 255) : pack_argb(255, 255, 255, 255));
            write_px(&src, x, y, c);
        }
    }
    CHECK(acc->sync_for_hw(acc->context, &src, NULL) == ASTER_OK, "sync src for hw");

    /* Clear dst to black */
    Aster2DFillOp clr = {
        .dst = &dst,
        .rect = { 0, 0, 32, 32 },
        .clip = NULL,
        .color = { 0, 0, 0, 255 },
        .blend = ASTER_2D_BLEND_SRC
    };
    CHECK(acc->fill_rect(acc->context, &clr) == ASTER_OK, "clear dst");

    /* Blit rotated 90 deg CW + 2x nearest scale + 50% global alpha */
    Aster2DBlitOp bop;
    memset(&bop, 0, sizeof(bop));
    bop.src = &src;
    bop.src_rect = (AsterPixelRect){ 0, 0, 16, 16 };
    bop.dst = &dst;
    bop.dst_rect = (AsterPixelRect){ 0, 0, 32, 32 };
    bop.blend = ASTER_2D_BLEND_SRC_OVER_PREMUL;
    bop.global_alpha = 128;
    bop.sampling = ASTER_IMAGE_NEAREST;
    bop.transform_flags = ASTER_2D_XFORM_ROT90;
    CHECK(acc->blit(acc->context, &bop) == ASTER_OK, "blit rot90 + scale + global_alpha");
    CHECK(acc->sync_for_cpu(acc->context, &dst, NULL) == ASTER_OK, "sync dst for cpu");

    /* After 90 deg CW rotation: TL <- old BL (blue), TR <- old TL (red), BL <- old BR (white), BR <- old TR (green) */
    uint32_t exp_tl = pack_argb(255, 0, 0, 128);
    uint32_t exp_tr = pack_argb(255, 128, 0, 0);
    uint32_t exp_bl = pack_argb(255, 128, 128, 128);
    uint32_t exp_br = pack_argb(255, 0, 128, 0);

    CHECK(max_channel_diff(read_px(&dst, 4, 4), exp_tl) <= 1, "rot90 TL=blue*0.5");
    CHECK(max_channel_diff(read_px(&dst, 24, 4), exp_tr) <= 1, "rot90 TR=red*0.5");
    CHECK(max_channel_diff(read_px(&dst, 4, 24), exp_bl) <= 1, "rot90 BL=white*0.5");
    CHECK(max_channel_diff(read_px(&dst, 24, 24), exp_br) <= 1, "rot90 BR=green*0.5");

    acc->free_surface(acc->context, &src);
    acc->free_surface(acc->context, &dst);
}

static void test_a8_mask_fill(const Aster2DAccelerator *acc)
{
    Aster2DSurface mask, dst;
    CHECK(acc->alloc_surface(acc->context, 16, 16, ASTER_2D_FMT_A8,
                             ASTER_2D_USAGE_MASK, &mask) == ASTER_OK, "alloc A8 mask");
    CHECK(acc->alloc_surface(acc->context, 16, 16, ASTER_2D_FMT_ARGB8888_PREMUL,
                             ASTER_2D_USAGE_TARGET, &dst) == ASTER_OK, "alloc mask dst");

    for (uint32_t y = 0; y < 16; ++y) {
        uint8_t *row = (uint8_t *)mask.vaddr + (size_t)y * mask.stride_bytes;
        for (uint32_t x = 0; x < 16; ++x) {
            row[x] = (x < 8) ? 0u : 255u;
        }
    }
    CHECK(acc->sync_for_hw(acc->context, &mask, NULL) == ASTER_OK, "sync mask");

    Aster2DFillOp bg = {
        .dst = &dst,
        .rect = { 0, 0, 16, 16 },
        .clip = NULL,
        .color = { 10, 20, 30, 255 },
        .blend = ASTER_2D_BLEND_SRC
    };
    CHECK(acc->fill_rect(acc->context, &bg) == ASTER_OK, "clear mask dst");

    Aster2DMaskFillOp mop = {
        .mask = &mask,
        .mask_rect = { 0, 0, 16, 16 },
        .dst = &dst,
        .dst_rect = { 0, 0, 16, 16 },
        .clip = NULL,
        .color = { 200, 100, 50, 255 },
        .blend = ASTER_2D_BLEND_SRC_OVER_PREMUL
    };
    CHECK(acc->mask_fill(acc->context, &mop) == ASTER_OK, "mask_fill");
    CHECK(acc->sync_for_cpu(acc->context, &dst, NULL) == ASTER_OK, "sync mask dst");

    CHECK(max_channel_diff(read_px(&dst, 2, 8), pack_argb(255, 10, 20, 30)) <= 1, "mask=0 preserves bg");
    CHECK(max_channel_diff(read_px(&dst, 12, 8), pack_argb(255, 200, 100, 50)) <= 1, "mask=255 paints fg");

    acc->free_surface(acc->context, &mask);
    acc->free_surface(acc->context, &dst);
}

static void test_gaussian_blur(const Aster2DAccelerator *acc)
{
    Aster2DSurface src, dst;
    CHECK(acc->alloc_surface(acc->context, 32, 32, ASTER_2D_FMT_ARGB8888_PREMUL,
                             ASTER_2D_USAGE_IMAGE, &src) == ASTER_OK, "alloc blur src");
    CHECK(acc->alloc_surface(acc->context, 32, 32, ASTER_2D_FMT_ARGB8888_PREMUL,
                             ASTER_2D_USAGE_TARGET, &dst) == ASTER_OK, "alloc blur dst");

    /* White square in the center on opaque black background */
    for (uint32_t y = 0; y < 32; ++y) {
        for (uint32_t x = 0; x < 32; ++x) {
            bool inside = (x >= 12 && x < 20 && y >= 12 && y < 20);
            write_px(&src, x, y, inside ? pack_argb(255, 255, 255, 255) : pack_argb(255, 0, 0, 0));
        }
    }
    CHECK(acc->sync_for_hw(acc->context, &src, NULL) == ASTER_OK, "sync blur src");

    Aster2DBlurOp blur = {
        .src = &src,
        .src_rect = { 0, 0, 32, 32 },
        .dst = &dst,
        .dst_rect = { 0, 0, 32, 32 },
        .radius_x = 4.0f,
        .radius_y = 4.0f
    };
    CHECK(acc->blur(acc->context, &blur) == ASTER_OK, "gaussian blur");
    CHECK(acc->sync_for_cpu(acc->context, &dst, NULL) == ASTER_OK, "sync blur dst");

    uint32_t center_r = (read_px(&dst, 16, 16) >> 16) & 0xFFu;
    uint32_t edge_r   = (read_px(&dst, 11, 16) >> 16) & 0xFFu;
    uint32_t far_r    = (read_px(&dst, 1, 1) >> 16) & 0xFFu;
    CHECK(center_r > 200u, "blur center stays bright");
    CHECK(edge_r > 20u && edge_r < 200u, "blur bleeds smoothly across edge");
    CHECK(far_r < 5u, "blur decays near zero far from box");

    acc->free_surface(acc->context, &src);
    acc->free_surface(acc->context, &dst);
}

int main(void)
{
    AsterMacosAcc2D *drv = aster_macos_acc2d_create(NULL);
    if (!drv) {
        fprintf(stderr, "[FAIL] Could not create Metal acc2d driver\n");
        return 1;
    }

    printf("[aster-macos-acc2d] device=%s unified_memory=%d\n",
           aster_macos_acc2d_device_name(drv),
           aster_macos_acc2d_has_unified_memory(drv) ? 1 : 0);

    Aster2DAccelerator acc = aster_macos_acc2d_accelerator(drv);
    test_caps_and_surface_lifecycle(drv, &acc);
    test_fill_and_blend_and_clip(&acc);
    test_blit_transform_and_global_alpha(&acc);
    test_a8_mask_fill(&acc);
    test_gaussian_blur(&acc);

    printf("[aster-macos-acc2d] peak_surface_bytes=%zu failures=%d\n",
           aster_macos_acc2d_peak_surface_bytes(drv), g_failures);

    aster_macos_acc2d_destroy(drv);
    return g_failures == 0 ? 0 : 1;
}
