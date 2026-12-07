/*
 * aster-macos-acc2d
 * macOS Metal + IOSurface implementation of Aster2DAccelerator | 2026-12-05
 * @link    : https://shezw.com
 * @author  : shezw
 * @email   : hello@shezw.com
 */
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include "aster_macos_acc2d.h"
#include "metal_shaders_embed.h"

#include <math.h>
#include <simd/simd.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t kSurfaceMagic = 0x414D3244u; /* 'AM2D' */
static const uint32_t kStrideAlignBytes = 64u;
static const uint32_t kMaxTexDim = 16384u;
static const int      kMaxBlurRadius = 64;

enum {
    SHADER_SOLID        = 0,
    SHADER_BLIT         = 1,
    SHADER_MASK         = 2,
    SHADER_MASK_BLIT    = 3,
    SHADER_COLOR_MATRIX = 4,
    SHADER_PERSP_BLIT   = 5,
    SHADER_COUNT        = 6
};

enum {
    BLEND_COUNT = 9
};

enum {
    DST_FMT_BGRA8 = 0,
    DST_FMT_RGBA8 = 1,
    DST_FMT_R8    = 2,
    DST_FMT_COUNT = 3
};

struct VertexIn {
    simd_float2 pos_px;
    simd_float2 uv;
};

struct PerspVertexIn {
    simd_float2 pos_px;
    simd_float2 uv;
    float       w_clip;
    float       _pad;
};

struct MaskBlitVertexIn {
    simd_float2 pos_px;
    simd_float2 uv;
    simd_float2 mask_uv;
};

struct ColorMatrixUniforms {
    simd_float4 row0;
    simd_float4 row1;
    simd_float4 row2;
    simd_float4 row3;
    simd_float4 bias;
    uint32_t    flags;
    uint32_t    _pad[3];
};

struct DrawUniforms {
    simd_float2 inv_dst_size;
    simd_float2 uv_min;
    simd_float2 uv_max;
    simd_float4 color;
    float       global_alpha;
    uint32_t    flags;
    simd_float2 _pad;
};

struct BlurUniforms {
    simd_int2 src_origin;
    simd_int2 src_size;
    simd_int2 dst_origin;
    simd_int2 dst_size;
    float     sigma;
    int32_t   radius;
    uint32_t  flags;
    uint32_t  _pad;
};

struct MetalSurfaceHandle {
    uint32_t          magic;
    IOSurfaceRef      io_surface;
    id<MTLTexture>    texture;
    MTLPixelFormat    mtl_format;
    Aster2DPixelFormat aster_format;
    uint32_t          width;
    uint32_t          height;
    uint32_t          stride_bytes;
    size_t            size_bytes;
    bool              cpu_locked;
};

struct AsterMacosAcc2D {
    id<MTLDevice>                 device;
    id<MTLCommandQueue>           queue;
    id<MTLLibrary>                library;
    id<MTLFunction>               fn_vert;
    id<MTLFunction>               fn_vert_persp;
    id<MTLFunction>               fn_vert_mask_blit;
    id<MTLFunction>               fn_frag[SHADER_COUNT];
    id<MTLRenderPipelineState>    pipelines[SHADER_COUNT][BLEND_COUNT][DST_FMT_COUNT];
    id<MTLComputePipelineState>   blur_h_pso;
    id<MTLComputePipelineState>   blur_v_pso;
    id<MTLSamplerState>           sampler_nearest;
    id<MTLSamplerState>           sampler_linear;

    /* Scratch intermediate texture for separable blur (grown lazily). */
    id<MTLTexture>                blur_tmp_tex;
    uint32_t                      blur_tmp_w;
    uint32_t                      blur_tmp_h;

    /* Active batch / command buffer state. */
    id<MTLCommandBuffer>          cmd_buf;
    id<MTLRenderCommandEncoder>   render_enc;
    id<MTLTexture>                render_dst_tex;
    id<MTLCommandBuffer>          last_submitted;
    bool                          in_batch;

    /* Optional presentation layer (unowned; caller keeps it alive). */
    __unsafe_unretained CAMetalLayer *metal_layer;

    /* Config, telemetry, and device metadata. */
    AsterMacosAcc2DConfig         config;
    char                          device_name[128];
    bool                          unified_memory;
    size_t                        live_bytes;
    size_t                        peak_bytes;
};

static inline uint32_t align_up_u32(uint32_t val, uint32_t align)
{
    return (val + align - 1u) & ~(align - 1u);
}

static bool map_pixel_format(Aster2DPixelFormat fmt,
                             MTLPixelFormat *out_mtl,
                             OSType *out_iosurf_fmt,
                             uint32_t *out_bpp)
{
    switch (fmt) {
    case ASTER_2D_FMT_ARGB8888_PREMUL:
    case ASTER_2D_FMT_XRGB8888:
    case ASTER_2D_FMT_ARGB8888_STRAIGHT:
        *out_mtl = MTLPixelFormatBGRA8Unorm;
        *out_iosurf_fmt = 0x42475241u; /* 'BGRA' */
        *out_bpp = 4u;
        return true;
    case ASTER_2D_FMT_ABGR8888_PREMUL:
        *out_mtl = MTLPixelFormatRGBA8Unorm;
        *out_iosurf_fmt = 0x52474241u; /* 'RGBA' */
        *out_bpp = 4u;
        return true;
    case ASTER_2D_FMT_A8:
        *out_mtl = MTLPixelFormatR8Unorm;
        *out_iosurf_fmt = 0x4C303038u; /* 'L008' */
        *out_bpp = 1u;
        return true;
    default:
        return false;
    }
}

static int dst_format_index(MTLPixelFormat fmt)
{
    switch (fmt) {
    case MTLPixelFormatBGRA8Unorm: return DST_FMT_BGRA8;
    case MTLPixelFormatRGBA8Unorm: return DST_FMT_RGBA8;
    case MTLPixelFormatR8Unorm:    return DST_FMT_R8;
    default:                       return -1;
    }
}

static MetalSurfaceHandle *unwrap_surface(const Aster2DSurface *s)
{
    if (!s || !s->hw_handle) return NULL;
    MetalSurfaceHandle *h = (MetalSurfaceHandle *)s->hw_handle;
    if (h->magic != kSurfaceMagic) return NULL;
    return h;
}

static void end_active_render_encoder(AsterMacosAcc2D *drv)
{
    if (drv->render_enc) {
        [drv->render_enc endEncoding];
        drv->render_enc = nil;
        drv->render_dst_tex = nil;
    }
}

static id<MTLCommandBuffer> ensure_command_buffer(AsterMacosAcc2D *drv)
{
    if (!drv->cmd_buf) {
        drv->cmd_buf = [drv->queue commandBuffer];
    }
    return drv->cmd_buf;
}

static void commit_if_not_batched(AsterMacosAcc2D *drv)
{
    if (drv->in_batch) return;
    end_active_render_encoder(drv);
    if (drv->cmd_buf) {
        id<MTLCommandBuffer> cb = drv->cmd_buf;
        drv->cmd_buf = nil;
        [cb commit];
        drv->last_submitted = cb;
    }
}

static void wait_all_gpu(AsterMacosAcc2D *drv)
{
    end_active_render_encoder(drv);
    if (drv->cmd_buf) {
        id<MTLCommandBuffer> cb = drv->cmd_buf;
        drv->cmd_buf = nil;
        [cb commit];
        drv->last_submitted = cb;
    }
    if (drv->last_submitted) {
        [drv->last_submitted waitUntilCompleted];
        drv->last_submitted = nil;
    }
}

static void ensure_surface_for_gpu(MetalSurfaceHandle *h)
{
#if defined(__aarch64__) && ASTER_MACOS_ACC2D_APPLE_SILICON_FAST
    /* Reserved for future Apple Silicon UMA lock-elision experiments. */
    (void)h;
#else
    if (h && h->cpu_locked && h->io_surface) {
        IOSurfaceUnlock(h->io_surface, 0, NULL);
        h->cpu_locked = false;
    }
#endif
}

static void ensure_surface_for_cpu(AsterMacosAcc2D *drv, Aster2DSurface *s, MetalSurfaceHandle *h)
{
    wait_all_gpu(drv);
#if defined(__aarch64__) && ASTER_MACOS_ACC2D_APPLE_SILICON_FAST
    (void)s;
    (void)h;
#else
    if (h && !h->cpu_locked && h->io_surface) {
        IOSurfaceLock(h->io_surface, 0, NULL);
        h->cpu_locked = true;
        if (s) {
            s->vaddr = IOSurfaceGetBaseAddress(h->io_surface);
        }
    }
#endif
}

static id<MTLRenderPipelineState> get_pipeline(AsterMacosAcc2D *drv,
                                               int shader_kind,
                                               Aster2DBlendMode blend,
                                               MTLPixelFormat dst_fmt)
{
    int fmt_idx = dst_format_index(dst_fmt);
    if (shader_kind < 0 || shader_kind >= SHADER_COUNT) return nil;
    if ((int)blend < 0 || (int)blend >= BLEND_COUNT) return nil;
    if (fmt_idx < 0 || fmt_idx >= DST_FMT_COUNT) return nil;

    id<MTLRenderPipelineState> cached = drv->pipelines[shader_kind][blend][fmt_idx];
    if (cached) return cached;

    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
    if (shader_kind == SHADER_PERSP_BLIT) {
        desc.vertexFunction = drv->fn_vert_persp;
    } else if (shader_kind == SHADER_MASK_BLIT) {
        desc.vertexFunction = drv->fn_vert_mask_blit;
    } else {
        desc.vertexFunction = drv->fn_vert;
    }
    desc.fragmentFunction = drv->fn_frag[shader_kind];

    MTLRenderPipelineColorAttachmentDescriptor *att = desc.colorAttachments[0];
    att.pixelFormat = dst_fmt;

    switch (blend) {
    case ASTER_2D_BLEND_SRC:
        att.blendingEnabled = NO;
        break;
    case ASTER_2D_BLEND_SRC_OVER_PREMUL:
    case ASTER_2D_BLEND_SRC_OVER_STRAIGHT:
        /* Shaders always output premultiplied RGBA for SRC_OVER modes. */
        att.blendingEnabled = YES;
        att.rgbBlendOperation = MTLBlendOperationAdd;
        att.alphaBlendOperation = MTLBlendOperationAdd;
        att.sourceRGBBlendFactor = MTLBlendFactorOne;
        att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        att.sourceAlphaBlendFactor = MTLBlendFactorOne;
        att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        break;
    case ASTER_2D_BLEND_CLEAR:
        att.blendingEnabled = YES;
        att.rgbBlendOperation = MTLBlendOperationAdd;
        att.alphaBlendOperation = MTLBlendOperationAdd;
        att.sourceRGBBlendFactor = MTLBlendFactorZero;
        att.destinationRGBBlendFactor = MTLBlendFactorZero;
        att.sourceAlphaBlendFactor = MTLBlendFactorZero;
        att.destinationAlphaBlendFactor = MTLBlendFactorZero;
        break;
    case ASTER_2D_BLEND_SRC_IN:
        att.blendingEnabled = YES;
        att.rgbBlendOperation = MTLBlendOperationAdd;
        att.alphaBlendOperation = MTLBlendOperationAdd;
        att.sourceRGBBlendFactor = MTLBlendFactorDestinationAlpha;
        att.destinationRGBBlendFactor = MTLBlendFactorZero;
        att.sourceAlphaBlendFactor = MTLBlendFactorDestinationAlpha;
        att.destinationAlphaBlendFactor = MTLBlendFactorZero;
        break;
    case ASTER_2D_BLEND_DST_OVER_PREMUL:
        att.blendingEnabled = YES;
        att.rgbBlendOperation = MTLBlendOperationAdd;
        att.alphaBlendOperation = MTLBlendOperationAdd;
        att.sourceRGBBlendFactor = MTLBlendFactorOneMinusDestinationAlpha;
        att.destinationRGBBlendFactor = MTLBlendFactorOne;
        att.sourceAlphaBlendFactor = MTLBlendFactorOneMinusDestinationAlpha;
        att.destinationAlphaBlendFactor = MTLBlendFactorOne;
        break;
    case ASTER_2D_BLEND_PLUS_LIGHTER:
        att.blendingEnabled = YES;
        att.rgbBlendOperation = MTLBlendOperationAdd;
        att.alphaBlendOperation = MTLBlendOperationAdd;
        att.sourceRGBBlendFactor = MTLBlendFactorOne;
        att.destinationRGBBlendFactor = MTLBlendFactorOne;
        att.sourceAlphaBlendFactor = MTLBlendFactorOne;
        att.destinationAlphaBlendFactor = MTLBlendFactorOne;
        break;
    case ASTER_2D_BLEND_SCREEN:
        att.blendingEnabled = YES;
        att.rgbBlendOperation = MTLBlendOperationAdd;
        att.alphaBlendOperation = MTLBlendOperationAdd;
        att.sourceRGBBlendFactor = MTLBlendFactorOne;
        att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceColor;
        att.sourceAlphaBlendFactor = MTLBlendFactorOne;
        att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        break;
    case ASTER_2D_BLEND_MULTIPLY:
        att.blendingEnabled = YES;
        att.rgbBlendOperation = MTLBlendOperationAdd;
        att.alphaBlendOperation = MTLBlendOperationAdd;
        att.sourceRGBBlendFactor = MTLBlendFactorDestinationColor;
        att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        att.sourceAlphaBlendFactor = MTLBlendFactorOne;
        att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        break;
    default:
        return nil;
    }

    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [drv->device newRenderPipelineStateWithDescriptor:desc error:&err];
    if (!pso) return nil;

    drv->pipelines[shader_kind][blend][fmt_idx] = pso;
    return pso;
}

static id<MTLRenderCommandEncoder> ensure_render_encoder(AsterMacosAcc2D *drv, id<MTLTexture> dst_tex)
{
    if (drv->render_enc && drv->render_dst_tex == dst_tex) {
        return drv->render_enc;
    }
    end_active_render_encoder(drv);

    id<MTLCommandBuffer> cb = ensure_command_buffer(drv);
    if (!cb) return nil;

    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = dst_tex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    drv->render_enc = [cb renderCommandEncoderWithDescriptor:rpd];
    drv->render_dst_tex = dst_tex;

    MTLViewport vp;
    vp.originX = 0.0;
    vp.originY = 0.0;
    vp.width = (double)dst_tex.width;
    vp.height = (double)dst_tex.height;
    vp.znear = 0.0;
    vp.zfar = 1.0;
    [drv->render_enc setViewport:vp];

    return drv->render_enc;
}

static bool compute_scissor(uint32_t dst_w,
                            uint32_t dst_h,
                            const AsterPixelRect *clip,
                            MTLScissorRect *out_scissor)
{
    uint32_t x0 = 0, y0 = 0, x1 = dst_w, y1 = dst_h;
    if (clip) {
        if (clip->x >= dst_w || clip->y >= dst_h || clip->width == 0 || clip->height == 0) {
            return false;
        }
        x0 = clip->x;
        y0 = clip->y;
        uint64_t cx1 = (uint64_t)clip->x + clip->width;
        uint64_t cy1 = (uint64_t)clip->y + clip->height;
        x1 = (cx1 > dst_w) ? dst_w : (uint32_t)cx1;
        y1 = (cy1 > dst_h) ? dst_h : (uint32_t)cy1;
        if (x1 <= x0 || y1 <= y0) return false;
    }
    out_scissor->x = x0;
    out_scissor->y = y0;
    out_scissor->width = x1 - x0;
    out_scissor->height = y1 - y0;
    return true;
}

/* ---------------- Aster2DAccelerator callbacks ---------------- */

static AsterStatus cb_query_caps(void *ctx, Aster2DCaps *out)
{
    AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
    if (!drv || !out) return ASTER_INVALID;

    memset(out, 0, sizeof(*out));
    out->abi_version = ASTER_ACC2D_ABI_VERSION;
    out->struct_size = sizeof(*out);
    out->driver_name = drv->device_name[0] ? drv->device_name : "macos-metal-iosurface";

    out->mem_caps = ASTER_2D_MEM_ALLOC_SURFACE;
#if defined(__aarch64__) && ASTER_MACOS_ACC2D_APPLE_SILICON_FAST
    if (drv->unified_memory) {
        out->mem_caps |= ASTER_2D_MEM_CACHE_COHERENT;
    }
#endif

    out->op_caps =
        ASTER_2D_CAP_SOLID_FILL |
        ASTER_2D_CAP_SOLID_FILL_BLEND |
        ASTER_2D_CAP_COPY_BLIT |
        ASTER_2D_CAP_FORMAT_CONVERT |
        ASTER_2D_CAP_BLEND_PREMUL_SRCOVER |
        ASTER_2D_CAP_BLEND_STRAIGHT_SRCOVER |
        ASTER_2D_CAP_GLOBAL_ALPHA |
        ASTER_2D_CAP_MULTI_ALPHA |
        ASTER_2D_CAP_PORTER_DUFF_EXT |
        ASTER_2D_CAP_SCALE_NEAREST |
        ASTER_2D_CAP_SCALE_BILINEAR |
        ASTER_2D_CAP_ROTATE_90_180_270 |
        ASTER_2D_CAP_MIRROR_XY |
        ASTER_2D_CAP_AFFINE_2D |
        ASTER_2D_CAP_SCALE_WITH_BLEND |
        ASTER_2D_CAP_ROTATE_WITH_BLEND |
        ASTER_2D_CAP_SCALE_WITH_MIRROR |
        ASTER_2D_CAP_CLIP_RECT |
        ASTER_2D_CAP_MASK_A8_FILL |
        ASTER_2D_CAP_GAUSSIAN_BLUR |
        ASTER_2D_CAP_ASYNC_BATCH |
        ASTER_2D_CAP_PRESENT |
        ASTER_2D_CAP_BLEND_MODES_EXT |
        ASTER_2D_CAP_COLOR_MATRIX |
        ASTER_2D_CAP_MASK_BLIT |
        ASTER_2D_CAP_PERSPECTIVE;

    const uint32_t supported_fmts =
        ASTER_2D_FMT_ARGB8888_PREMUL |
        ASTER_2D_FMT_XRGB8888 |
        ASTER_2D_FMT_ARGB8888_STRAIGHT |
        ASTER_2D_FMT_ABGR8888_PREMUL |
        ASTER_2D_FMT_A8;
    out->src_formats = supported_fmts;
    out->dst_formats = supported_fmts;

    out->addr_align_bytes = 64u;
    out->stride_align_bytes = kStrideAlignBytes;
    out->size_align_bytes = 4096u;
    out->rect_x_align = 1u;
    out->rect_y_align = 1u;
    out->rect_w_align = 1u;
    out->rect_h_align = 1u;

    out->min_width = 1u;
    out->min_height = 1u;
    out->max_src_width = kMaxTexDim;
    out->max_src_height = kMaxTexDim;
    out->max_dst_width = kMaxTexDim;
    out->max_dst_height = kMaxTexDim;
    out->min_scale_q16 = 0x00000100u; /* 1/256x */
    out->max_scale_q16 = 0x01000000u; /* 256x */

    out->min_fill_area_px = drv->config.min_fill_area_px ? drv->config.min_fill_area_px : 4096u;
    out->min_blit_area_px = drv->config.min_blit_area_px ? drv->config.min_blit_area_px : 2048u;
    out->min_blend_area_px = drv->config.min_blend_area_px ? drv->config.min_blend_area_px : 1024u;
    return ASTER_OK;
}

static AsterStatus cb_alloc_surface(void *ctx,
                                    uint32_t width,
                                    uint32_t height,
                                    Aster2DPixelFormat format,
                                    uint32_t usage,
                                    Aster2DSurface *out_surface)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !out_surface || width == 0 || height == 0) return ASTER_INVALID;
        if (width > kMaxTexDim || height > kMaxTexDim) return ASTER_LIMIT;

        MTLPixelFormat mtl_fmt = MTLPixelFormatInvalid;
        OSType iosurf_fmt = 0;
        uint32_t bpp = 0;
        if (!map_pixel_format(format, &mtl_fmt, &iosurf_fmt, &bpp)) {
            return ASTER_UNSUPPORTED;
        }

        uint32_t stride = align_up_u32(width * bpp, kStrideAlignBytes);
        size_t alloc_size = (size_t)stride * (size_t)height;
        if (drv->config.surface_budget_bytes > 0 &&
            drv->live_bytes + alloc_size > drv->config.surface_budget_bytes) {
            return ASTER_NOMEM;
        }

        NSDictionary *props = @{
            (__bridge NSString *)kIOSurfaceWidth           : @(width),
            (__bridge NSString *)kIOSurfaceHeight          : @(height),
            (__bridge NSString *)kIOSurfaceBytesPerElement : @(bpp),
            (__bridge NSString *)kIOSurfaceBytesPerRow     : @(stride),
            (__bridge NSString *)kIOSurfaceAllocSize       : @(alloc_size),
            (__bridge NSString *)kIOSurfacePixelFormat     : @(iosurf_fmt),
        };

        IOSurfaceRef io_surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!io_surface) return ASTER_NOMEM;

        MTLTextureDescriptor *tdesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mtl_fmt
                                                                                         width:width
                                                                                        height:height
                                                                                     mipmapped:NO];
        tdesc.storageMode = MTLStorageModeShared;
        tdesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;

        id<MTLTexture> tex = [drv->device newTextureWithDescriptor:tdesc iosurface:io_surface plane:0];
        if (!tex) {
            CFRelease(io_surface);
            return ASTER_NOMEM;
        }

        MetalSurfaceHandle *h = (MetalSurfaceHandle *)calloc(1, sizeof(MetalSurfaceHandle));
        if (!h) {
            CFRelease(io_surface);
            return ASTER_NOMEM;
        }

        /* Start CPU-locked so vaddr is immediately valid for software fallback. */
        IOSurfaceLock(io_surface, 0, NULL);
        void *vaddr = IOSurfaceGetBaseAddress(io_surface);
        if (!vaddr) {
            IOSurfaceUnlock(io_surface, 0, NULL);
            free(h);
            CFRelease(io_surface);
            return ASTER_NOMEM;
        }

        h->magic = kSurfaceMagic;
        h->io_surface = io_surface;
        h->texture = tex;
        h->mtl_format = mtl_fmt;
        h->aster_format = format;
        h->width = width;
        h->height = height;
        h->stride_bytes = (uint32_t)IOSurfaceGetBytesPerRow(io_surface);
        h->size_bytes = IOSurfaceGetAllocSize(io_surface);
        h->cpu_locked = true;

        drv->live_bytes += h->size_bytes;
        if (drv->live_bytes > drv->peak_bytes) {
            drv->peak_bytes = drv->live_bytes;
        }

        memset(out_surface, 0, sizeof(*out_surface));
        out_surface->hw_handle = h;
        out_surface->vaddr = vaddr;
        out_surface->width = width;
        out_surface->height = height;
        out_surface->stride_bytes = h->stride_bytes;
        out_surface->size_bytes = h->size_bytes;
        out_surface->format = format;
        out_surface->usage = usage;
        out_surface->flags = (format == ASTER_2D_FMT_XRGB8888) ? ASTER_2D_SURFACE_OPAQUE : 0u;
#if defined(__aarch64__) && ASTER_MACOS_ACC2D_APPLE_SILICON_FAST
        if (drv->unified_memory) {
            out_surface->flags |= ASTER_2D_SURFACE_CACHE_COHERENT;
        }
#endif
        out_surface->domain = ASTER_2D_DOMAIN_CLEAN;
        return ASTER_OK;
    }
}

static void cb_free_surface(void *ctx, Aster2DSurface *surface)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        MetalSurfaceHandle *h = unwrap_surface(surface);
        if (!drv || !h) return;

        /* Ensure no in-flight GPU command still references this texture. */
        wait_all_gpu(drv);

        if (h->cpu_locked && h->io_surface) {
            IOSurfaceUnlock(h->io_surface, 0, NULL);
            h->cpu_locked = false;
        }
        if (drv->live_bytes >= h->size_bytes) {
            drv->live_bytes -= h->size_bytes;
        } else {
            drv->live_bytes = 0;
        }

        h->texture = nil;
        if (h->io_surface) {
            CFRelease(h->io_surface);
            h->io_surface = NULL;
        }
        h->magic = 0;
        free(h);

        surface->hw_handle = NULL;
        surface->vaddr = NULL;
    }
}

static AsterStatus cb_sync_for_hw(void *ctx, Aster2DSurface *surface, const AsterPixelRect *rect)
{
    (void)ctx;
    (void)rect;
    MetalSurfaceHandle *h = unwrap_surface(surface);
    if (!h) return ASTER_INVALID;
    ensure_surface_for_gpu(h);
    return ASTER_OK;
}

static AsterStatus cb_sync_for_cpu(void *ctx, Aster2DSurface *surface, const AsterPixelRect *rect)
{
    (void)rect;
    AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
    MetalSurfaceHandle *h = unwrap_surface(surface);
    if (!drv || !h) return ASTER_INVALID;
    ensure_surface_for_cpu(drv, surface, h);
    return ASTER_OK;
}

static AsterStatus cb_begin_batch(void *ctx)
{
    AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
    if (!drv) return ASTER_INVALID;
    drv->in_batch = true;
    return ASTER_OK;
}

static AsterStatus cb_submit_batch(void *ctx)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv) return ASTER_INVALID;
        drv->in_batch = false;
        end_active_render_encoder(drv);
        if (drv->cmd_buf) {
            id<MTLCommandBuffer> cb = drv->cmd_buf;
            drv->cmd_buf = nil;
            [cb commit];
            drv->last_submitted = cb;
        }
        return ASTER_OK;
    }
}

static AsterStatus cb_wait(void *ctx, uint64_t timeout_ns)
{
    (void)timeout_ns;
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv) return ASTER_INVALID;
        wait_all_gpu(drv);
        return ASTER_OK;
    }
}

static AsterStatus cb_fill_rect(void *ctx, const Aster2DFillOp *op)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !op) return ASTER_INVALID;
        if (op->rect.width == 0 || op->rect.height == 0) return ASTER_OK;

        MetalSurfaceHandle *dst = unwrap_surface(op->dst);
        if (!dst) return ASTER_UNSUPPORTED;

        MTLScissorRect scissor;
        if (!compute_scissor(dst->width, dst->height, op->clip, &scissor)) {
            return ASTER_OK;
        }

        id<MTLRenderPipelineState> pso = get_pipeline(drv, SHADER_SOLID, op->blend, dst->mtl_format);
        if (!pso) return ASTER_UNSUPPORTED;

        ensure_surface_for_gpu(dst);

        id<MTLRenderCommandEncoder> enc = ensure_render_encoder(drv, dst->texture);
        if (!enc) return ASTER_IO;

        float x0 = (float)op->rect.x;
        float y0 = (float)op->rect.y;
        float x1 = (float)(op->rect.x + op->rect.width);
        float y1 = (float)(op->rect.y + op->rect.height);

        VertexIn verts[4] = {
            { { x0, y0 }, { 0.0f, 0.0f } },
            { { x1, y0 }, { 1.0f, 0.0f } },
            { { x0, y1 }, { 0.0f, 1.0f } },
            { { x1, y1 }, { 1.0f, 1.0f } },
        };

        float a = (float)op->color.a / 255.0f;
        float r = (float)op->color.r / 255.0f;
        float g = (float)op->color.g / 255.0f;
        float b = (float)op->color.b / 255.0f;

        /* Convert straight AsterColor to premultiplied unless target is straight format with SRC. */
        bool keep_straight = (op->blend == ASTER_2D_BLEND_SRC &&
                              dst->aster_format == ASTER_2D_FMT_ARGB8888_STRAIGHT);
        DrawUniforms u;
        memset(&u, 0, sizeof(u));
        u.inv_dst_size = simd_make_float2(1.0f / (float)dst->width, 1.0f / (float)dst->height);
        u.color = keep_straight ? simd_make_float4(r, g, b, a)
                                : simd_make_float4(r * a, g * a, b * a, a);
        u.global_alpha = 1.0f;
        if (dst->aster_format == ASTER_2D_FMT_XRGB8888 && op->blend == ASTER_2D_BLEND_SRC) {
            u.flags |= 4u;
        }

        [enc setRenderPipelineState:pso];
        [enc setScissorRect:scissor];
        [enc setVertexBytes:verts length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

        commit_if_not_batched(drv);
        return ASTER_OK;
    }
}

static AsterStatus cb_blit(void *ctx, const Aster2DBlitOp *op)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !op) return ASTER_INVALID;
        if (op->src_rect.width == 0 || op->src_rect.height == 0 ||
            op->dst_rect.width == 0 || op->dst_rect.height == 0) {
            return ASTER_OK;
        }

        MetalSurfaceHandle *src = unwrap_surface(op->src);
        MetalSurfaceHandle *dst = unwrap_surface(op->dst);
        if (!src || !dst) return ASTER_UNSUPPORTED;

        /* Reject self-blit to avoid read/write texture hazard without hidden copies. */
        if (src == dst) return ASTER_UNSUPPORTED;

        if (op->src_rect.x + op->src_rect.width > src->width ||
            op->src_rect.y + op->src_rect.height > src->height) {
            return ASTER_INVALID;
        }

        MTLScissorRect scissor;
        if (!compute_scissor(dst->width, dst->height, op->clip, &scissor)) {
            return ASTER_OK;
        }

        id<MTLRenderPipelineState> pso = get_pipeline(drv, SHADER_BLIT, op->blend, dst->mtl_format);
        if (!pso) return ASTER_UNSUPPORTED;

        ensure_surface_for_gpu(src);
        ensure_surface_for_gpu(dst);

        /* If src was being rendered to in the current pass, close that pass first. */
        if (drv->render_enc && drv->render_dst_tex == src->texture) {
            end_active_render_encoder(drv);
        }

        id<MTLRenderCommandEncoder> enc = ensure_render_encoder(drv, dst->texture);
        if (!enc) return ASTER_IO;

        float inv_sw = 1.0f / (float)src->width;
        float inv_sh = 1.0f / (float)src->height;
        float u0 = (float)op->src_rect.x * inv_sw;
        float v0 = (float)op->src_rect.y * inv_sh;
        float u1 = (float)(op->src_rect.x + op->src_rect.width) * inv_sw;
        float v1 = (float)(op->src_rect.y + op->src_rect.height) * inv_sh;

        /* 4 corners in TL, TR, BL, BR order. */
        simd_float2 uvs[4] = {
            { u0, v0 }, /* TL */
            { u1, v0 }, /* TR */
            { u0, v1 }, /* BL */
            { u1, v1 }, /* BR */
        };

        /* Apply orthogonal flip and rotation to UVs when not using affine. */
        if ((op->transform_flags & ASTER_2D_XFORM_AFFINE) == 0u) {
            if (op->transform_flags & ASTER_2D_XFORM_FLIP_H) {
                simd_float2 t0 = uvs[0]; uvs[0] = uvs[1]; uvs[1] = t0;
                simd_float2 t1 = uvs[2]; uvs[2] = uvs[3]; uvs[3] = t1;
            }
            if (op->transform_flags & ASTER_2D_XFORM_FLIP_V) {
                simd_float2 t0 = uvs[0]; uvs[0] = uvs[2]; uvs[2] = t0;
                simd_float2 t1 = uvs[1]; uvs[1] = uvs[3]; uvs[3] = t1;
            }
            if (op->transform_flags & ASTER_2D_XFORM_ROT90) {
                /* 90 deg CW: dst TL<-src BL, TR<-TL, BL<-BR, BR<-TR */
                simd_float2 tl = uvs[2], tr = uvs[0], bl = uvs[3], br = uvs[1];
                uvs[0] = tl; uvs[1] = tr; uvs[2] = bl; uvs[3] = br;
            } else if (op->transform_flags & ASTER_2D_XFORM_ROT180) {
                simd_float2 tl = uvs[3], tr = uvs[2], bl = uvs[1], br = uvs[0];
                uvs[0] = tl; uvs[1] = tr; uvs[2] = bl; uvs[3] = br;
            } else if (op->transform_flags & ASTER_2D_XFORM_ROT270) {
                /* 270 deg CW: dst TL<-src TR, TR<-BR, BL<-TL, BR<-BL */
                simd_float2 tl = uvs[1], tr = uvs[3], bl = uvs[0], br = uvs[2];
                uvs[0] = tl; uvs[1] = tr; uvs[2] = bl; uvs[3] = br;
            }
        }

        float dx0 = (float)op->dst_rect.x;
        float dy0 = (float)op->dst_rect.y;
        float dx1 = (float)(op->dst_rect.x + op->dst_rect.width);
        float dy1 = (float)(op->dst_rect.y + op->dst_rect.height);

        simd_float2 pos[4] = {
            { dx0, dy0 },
            { dx1, dy0 },
            { dx0, dy1 },
            { dx1, dy1 },
        };

        if (op->transform_flags & ASTER_2D_XFORM_AFFINE) {
            const AsterTransform m = op->affine;
            for (int i = 0; i < 4; ++i) {
                float x = pos[i].x;
                float y = pos[i].y;
                pos[i].x = m.a * x + m.c * y + m.e;
                pos[i].y = m.b * x + m.d * y + m.f;
            }
        }

        VertexIn verts[4] = {
            { pos[0], uvs[0] },
            { pos[1], uvs[1] },
            { pos[2], uvs[2] },
            { pos[3], uvs[3] },
        };

        bool use_linear = (op->sampling == ASTER_IMAGE_BILINEAR);
        /* Avoid half-texel inset collapse on 1px dimensions. */
        float pad_u = (use_linear && op->src_rect.width > 1u) ? (0.5f * inv_sw) : 0.0f;
        float pad_v = (use_linear && op->src_rect.height > 1u) ? (0.5f * inv_sh) : 0.0f;

        DrawUniforms u;
        memset(&u, 0, sizeof(u));
        u.inv_dst_size = simd_make_float2(1.0f / (float)dst->width, 1.0f / (float)dst->height);
        u.uv_min = simd_make_float2(u0 + pad_u, v0 + pad_v);
        u.uv_max = simd_make_float2(u1 - pad_u, v1 - pad_v);
        u.global_alpha = (float)op->global_alpha / 255.0f;

        if (src->aster_format == ASTER_2D_FMT_XRGB8888 ||
            (op->src->flags & ASTER_2D_SURFACE_OPAQUE) != 0u) {
            u.flags |= 1u;
        } else if (src->aster_format == ASTER_2D_FMT_ARGB8888_STRAIGHT ||
                   op->blend == ASTER_2D_BLEND_SRC_OVER_STRAIGHT) {
            u.flags |= 2u;
        }
        if (dst->aster_format == ASTER_2D_FMT_XRGB8888 && op->blend == ASTER_2D_BLEND_SRC) {
            u.flags |= 4u;
        }

        [enc setRenderPipelineState:pso];
        [enc setScissorRect:scissor];
        [enc setVertexBytes:verts length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:src->texture atIndex:0];
        [enc setFragmentSamplerState:(use_linear ? drv->sampler_linear : drv->sampler_nearest) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

        commit_if_not_batched(drv);
        return ASTER_OK;
    }
}

static AsterStatus cb_mask_fill(void *ctx, const Aster2DMaskFillOp *op)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !op) return ASTER_INVALID;
        if (op->mask_rect.width == 0 || op->mask_rect.height == 0 ||
            op->dst_rect.width == 0 || op->dst_rect.height == 0) {
            return ASTER_OK;
        }

        MetalSurfaceHandle *mask = unwrap_surface(op->mask);
        MetalSurfaceHandle *dst = unwrap_surface(op->dst);
        if (!mask || !dst) return ASTER_UNSUPPORTED;
        if (mask->aster_format != ASTER_2D_FMT_A8) return ASTER_UNSUPPORTED;
        if (op->mask_rect.x + op->mask_rect.width > mask->width ||
            op->mask_rect.y + op->mask_rect.height > mask->height) {
            return ASTER_INVALID;
        }

        MTLScissorRect scissor;
        if (!compute_scissor(dst->width, dst->height, op->clip, &scissor)) {
            return ASTER_OK;
        }

        id<MTLRenderPipelineState> pso = get_pipeline(drv, SHADER_MASK, op->blend, dst->mtl_format);
        if (!pso) return ASTER_UNSUPPORTED;

        ensure_surface_for_gpu(mask);
        ensure_surface_for_gpu(dst);

        if (drv->render_enc && drv->render_dst_tex == mask->texture) {
            end_active_render_encoder(drv);
        }

        id<MTLRenderCommandEncoder> enc = ensure_render_encoder(drv, dst->texture);
        if (!enc) return ASTER_IO;

        float inv_mw = 1.0f / (float)mask->width;
        float inv_mh = 1.0f / (float)mask->height;
        float u0 = (float)op->mask_rect.x * inv_mw;
        float v0 = (float)op->mask_rect.y * inv_mh;
        float u1 = (float)(op->mask_rect.x + op->mask_rect.width) * inv_mw;
        float v1 = (float)(op->mask_rect.y + op->mask_rect.height) * inv_mh;

        float dx0 = (float)op->dst_rect.x;
        float dy0 = (float)op->dst_rect.y;
        float dx1 = (float)(op->dst_rect.x + op->dst_rect.width);
        float dy1 = (float)(op->dst_rect.y + op->dst_rect.height);

        VertexIn verts[4] = {
            { { dx0, dy0 }, { u0, v0 } },
            { { dx1, dy0 }, { u1, v0 } },
            { { dx0, dy1 }, { u0, v1 } },
            { { dx1, dy1 }, { u1, v1 } },
        };

        DrawUniforms u;
        memset(&u, 0, sizeof(u));
        u.inv_dst_size = simd_make_float2(1.0f / (float)dst->width, 1.0f / (float)dst->height);
        u.uv_min = simd_make_float2(u0, v0);
        u.uv_max = simd_make_float2(u1, v1);
        u.color = simd_make_float4((float)op->color.r / 255.0f,
                                   (float)op->color.g / 255.0f,
                                   (float)op->color.b / 255.0f,
                                   (float)op->color.a / 255.0f);
        u.global_alpha = 1.0f;
        if (dst->aster_format == ASTER_2D_FMT_XRGB8888 && op->blend == ASTER_2D_BLEND_SRC) {
            u.flags |= 4u;
        }

        [enc setRenderPipelineState:pso];
        [enc setScissorRect:scissor];
        [enc setVertexBytes:verts length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:mask->texture atIndex:0];
        [enc setFragmentSamplerState:drv->sampler_nearest atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

        commit_if_not_batched(drv);
        return ASTER_OK;
    }
}

static bool ensure_blur_scratch(AsterMacosAcc2D *drv, uint32_t w, uint32_t h)
{
    if (drv->blur_tmp_tex && drv->blur_tmp_w >= w && drv->blur_tmp_h >= h) {
        return true;
    }
    uint32_t nw = (w > drv->blur_tmp_w) ? align_up_u32(w, 64u) : drv->blur_tmp_w;
    uint32_t nh = (h > drv->blur_tmp_h) ? align_up_u32(h, 64u) : drv->blur_tmp_h;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:nw
                                                                                 height:nh
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> t = [drv->device newTextureWithDescriptor:td];
    if (!t) return false;
    drv->blur_tmp_tex = t;
    drv->blur_tmp_w = nw;
    drv->blur_tmp_h = nh;
    return true;
}

static AsterStatus cb_blur(void *ctx, const Aster2DBlurOp *op)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !op) return ASTER_INVALID;
        if (!drv->blur_h_pso || !drv->blur_v_pso) return ASTER_UNSUPPORTED;
        if (op->src_rect.width == 0 || op->src_rect.height == 0 ||
            op->dst_rect.width == 0 || op->dst_rect.height == 0) {
            return ASTER_OK;
        }

        MetalSurfaceHandle *src = unwrap_surface(op->src);
        MetalSurfaceHandle *dst = unwrap_surface(op->dst);
        if (!src || !dst) return ASTER_UNSUPPORTED;
        if (op->src_rect.width != op->dst_rect.width ||
            op->src_rect.height != op->dst_rect.height) {
            return ASTER_UNSUPPORTED;
        }
        if (op->src_rect.x + op->src_rect.width > src->width ||
            op->src_rect.y + op->src_rect.height > src->height ||
            op->dst_rect.x + op->dst_rect.width > dst->width ||
            op->dst_rect.y + op->dst_rect.height > dst->height) {
            return ASTER_INVALID;
        }

        float sigma_x = op->radius_x * 0.5f;
        float sigma_y = op->radius_y * 0.5f;
        int rad_x = (sigma_x > 0.001f) ? (int)ceilf(sigma_x * 3.0f) : 0;
        int rad_y = (sigma_y > 0.001f) ? (int)ceilf(sigma_y * 3.0f) : 0;
        if (rad_x > kMaxBlurRadius || rad_y > kMaxBlurRadius) {
            return ASTER_UNSUPPORTED;
        }

        if (!ensure_blur_scratch(drv, op->src_rect.width, op->src_rect.height)) {
            return ASTER_NOMEM;
        }

        ensure_surface_for_gpu(src);
        ensure_surface_for_gpu(dst);
        end_active_render_encoder(drv);

        id<MTLCommandBuffer> cb = ensure_command_buffer(drv);
        if (!cb) return ASTER_IO;

        id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
        if (!cenc) return ASTER_IO;

        BlurUniforms uh;
        memset(&uh, 0, sizeof(uh));
        uh.src_origin = simd_make_int2((int32_t)op->src_rect.x, (int32_t)op->src_rect.y);
        uh.src_size   = simd_make_int2((int32_t)op->src_rect.width, (int32_t)op->src_rect.height);
        uh.dst_origin = simd_make_int2(0, 0);
        uh.dst_size   = uh.src_size;
        uh.sigma      = sigma_x;
        uh.radius     = rad_x;
        if (src->aster_format == ASTER_2D_FMT_XRGB8888) uh.flags |= 1u;

        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize grid_h = MTLSizeMake((op->src_rect.width + 15u) / 16u,
                                     (op->src_rect.height + 15u) / 16u, 1);

        [cenc setComputePipelineState:drv->blur_h_pso];
        [cenc setTexture:src->texture atIndex:0];
        [cenc setTexture:drv->blur_tmp_tex atIndex:1];
        [cenc setBytes:&uh length:sizeof(uh) atIndex:0];
        [cenc dispatchThreadgroups:grid_h threadsPerThreadgroup:tg];

        BlurUniforms uv = uh;
        uv.dst_origin = simd_make_int2((int32_t)op->dst_rect.x, (int32_t)op->dst_rect.y);
        uv.dst_size   = simd_make_int2((int32_t)op->dst_rect.width, (int32_t)op->dst_rect.height);
        uv.sigma      = sigma_y;
        uv.radius     = rad_y;
        uv.flags      = (dst->aster_format == ASTER_2D_FMT_XRGB8888) ? 2u : 0u;

        MTLSize grid_v = MTLSizeMake((op->dst_rect.width + 15u) / 16u,
                                     (op->dst_rect.height + 15u) / 16u, 1);

        [cenc setComputePipelineState:drv->blur_v_pso];
        [cenc setTexture:drv->blur_tmp_tex atIndex:0];
        [cenc setTexture:dst->texture atIndex:1];
        [cenc setBytes:&uv length:sizeof(uv) atIndex:0];
        [cenc dispatchThreadgroups:grid_v threadsPerThreadgroup:tg];

        [cenc endEncoding];
        commit_if_not_batched(drv);
        return ASTER_OK;
    }
}

static AsterStatus cb_mask_blit(void *ctx, const Aster2DMaskBlitOp *op)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !op) return ASTER_INVALID;
        if (!op->src_rect.width || !op->src_rect.height ||
            !op->mask_rect.width || !op->mask_rect.height ||
            !op->dst_rect.width || !op->dst_rect.height) {
            return ASTER_OK;
        }
        MetalSurfaceHandle *src = unwrap_surface(op->src);
        MetalSurfaceHandle *mask = unwrap_surface(op->mask);
        MetalSurfaceHandle *dst = unwrap_surface(op->dst);
        if (!src || !mask || !dst) return ASTER_UNSUPPORTED;
        if (mask->aster_format != ASTER_2D_FMT_A8) return ASTER_UNSUPPORTED;

        MTLScissorRect scissor;
        if (!compute_scissor(dst->width, dst->height, op->clip, &scissor)) {
            return ASTER_OK;
        }
        id<MTLRenderPipelineState> pso = get_pipeline(drv, SHADER_MASK_BLIT, op->blend, dst->mtl_format);
        if (!pso) return ASTER_UNSUPPORTED;

        ensure_surface_for_gpu(src);
        ensure_surface_for_gpu(mask);
        ensure_surface_for_gpu(dst);

        id<MTLRenderCommandEncoder> enc = ensure_render_encoder(drv, dst->texture);
        if (!enc) return ASTER_IO;

        float inv_sw = 1.0f / (float)src->width;
        float inv_sh = 1.0f / (float)src->height;
        float su0 = (float)op->src_rect.x * inv_sw;
        float sv0 = (float)op->src_rect.y * inv_sh;
        float su1 = (float)(op->src_rect.x + op->src_rect.width) * inv_sw;
        float sv1 = (float)(op->src_rect.y + op->src_rect.height) * inv_sh;

        float inv_mw = 1.0f / (float)mask->width;
        float inv_mh = 1.0f / (float)mask->height;
        float mu0 = (float)op->mask_rect.x * inv_mw;
        float mv0 = (float)op->mask_rect.y * inv_mh;
        float mu1 = (float)(op->mask_rect.x + op->mask_rect.width) * inv_mw;
        float mv1 = (float)(op->mask_rect.y + op->mask_rect.height) * inv_mh;

        float dx0 = (float)op->dst_rect.x;
        float dy0 = (float)op->dst_rect.y;
        float dx1 = dx0 + (float)op->dst_rect.width;
        float dy1 = dy0 + (float)op->dst_rect.height;

        MaskBlitVertexIn verts[4] = {
            { { dx0, dy0 }, { su0, sv0 }, { mu0, mv0 } },
            { { dx1, dy0 }, { su1, sv0 }, { mu1, mv0 } },
            { { dx0, dy1 }, { su0, sv1 }, { mu0, mv1 } },
            { { dx1, dy1 }, { su1, sv1 }, { mu1, mv1 } },
        };

        DrawUniforms u;
        memset(&u, 0, sizeof(u));
        u.inv_dst_size = simd_make_float2(1.0f / (float)dst->width, 1.0f / (float)dst->height);
        u.uv_min = simd_make_float2(su0 + 0.5f * inv_sw, sv0 + 0.5f * inv_sh);
        u.uv_max = simd_make_float2(su1 - 0.5f * inv_sw, sv1 - 0.5f * inv_sh);
        if (u.uv_min.x > u.uv_max.x) u.uv_min.x = u.uv_max.x = 0.5f * (su0 + su1);
        if (u.uv_min.y > u.uv_max.y) u.uv_min.y = u.uv_max.y = 0.5f * (sv0 + sv1);
        u.global_alpha = (float)op->global_alpha / 255.0f;
        if (src->aster_format == ASTER_2D_FMT_XRGB8888) u.flags |= 1u;
        else if (src->aster_format == ASTER_2D_FMT_ARGB8888_STRAIGHT) u.flags |= 2u;
        if (dst->aster_format == ASTER_2D_FMT_XRGB8888 && op->blend == ASTER_2D_BLEND_SRC) u.flags |= 4u;

        id<MTLSamplerState> src_samp = (op->sampling == ASTER_IMAGE_NEAREST) ? drv->sampler_nearest : drv->sampler_linear;
        bool mask_1to1 = (op->mask_rect.width == op->dst_rect.width && op->mask_rect.height == op->dst_rect.height);
        id<MTLSamplerState> mask_samp = mask_1to1 ? drv->sampler_nearest : drv->sampler_linear;

        [enc setRenderPipelineState:pso];
        [enc setScissorRect:scissor];
        [enc setVertexBytes:verts length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:src->texture atIndex:0];
        [enc setFragmentTexture:mask->texture atIndex:1];
        [enc setFragmentSamplerState:src_samp atIndex:0];
        [enc setFragmentSamplerState:mask_samp atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        commit_if_not_batched(drv);
        return ASTER_OK;
    }
}

static AsterStatus cb_color_matrix(void *ctx, const Aster2DColorMatrixOp *op)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !op) return ASTER_INVALID;
        if (!op->src_rect.width || !op->src_rect.height ||
            !op->dst_rect.width || !op->dst_rect.height) {
            return ASTER_OK;
        }
        MetalSurfaceHandle *src = unwrap_surface(op->src);
        MetalSurfaceHandle *dst = unwrap_surface(op->dst);
        if (!src || !dst) return ASTER_UNSUPPORTED;

        MTLScissorRect scissor;
        if (!compute_scissor(dst->width, dst->height, NULL, &scissor)) return ASTER_OK;
        id<MTLRenderPipelineState> pso = get_pipeline(drv, SHADER_COLOR_MATRIX, ASTER_2D_BLEND_SRC, dst->mtl_format);
        if (!pso) return ASTER_UNSUPPORTED;

        ensure_surface_for_gpu(src);
        ensure_surface_for_gpu(dst);

        id<MTLRenderCommandEncoder> enc = ensure_render_encoder(drv, dst->texture);
        if (!enc) return ASTER_IO;

        float inv_sw = 1.0f / (float)src->width;
        float inv_sh = 1.0f / (float)src->height;
        float su0 = (float)op->src_rect.x * inv_sw;
        float sv0 = (float)op->src_rect.y * inv_sh;
        float su1 = (float)(op->src_rect.x + op->src_rect.width) * inv_sw;
        float sv1 = (float)(op->src_rect.y + op->src_rect.height) * inv_sh;

        float dx0 = (float)op->dst_rect.x;
        float dy0 = (float)op->dst_rect.y;
        float dx1 = dx0 + (float)op->dst_rect.width;
        float dy1 = dy0 + (float)op->dst_rect.height;

        VertexIn verts[4] = {
            { { dx0, dy0 }, { su0, sv0 } },
            { { dx1, dy0 }, { su1, sv0 } },
            { { dx0, dy1 }, { su0, sv1 } },
            { { dx1, dy1 }, { su1, sv1 } },
        };

        DrawUniforms u;
        memset(&u, 0, sizeof(u));
        u.inv_dst_size = simd_make_float2(1.0f / (float)dst->width, 1.0f / (float)dst->height);
        u.uv_min = simd_make_float2(su0 + 0.5f * inv_sw, sv0 + 0.5f * inv_sh);
        u.uv_max = simd_make_float2(su1 - 0.5f * inv_sw, sv1 - 0.5f * inv_sh);
        if (u.uv_min.x > u.uv_max.x) u.uv_min.x = u.uv_max.x = 0.5f * (su0 + su1);
        if (u.uv_min.y > u.uv_max.y) u.uv_min.y = u.uv_max.y = 0.5f * (sv0 + sv1);

        ColorMatrixUniforms cm;
        memset(&cm, 0, sizeof(cm));
        cm.row0 = simd_make_float4(op->matrix[0],  op->matrix[1],  op->matrix[2],  op->matrix[3]);
        cm.row1 = simd_make_float4(op->matrix[5],  op->matrix[6],  op->matrix[7],  op->matrix[8]);
        cm.row2 = simd_make_float4(op->matrix[10], op->matrix[11], op->matrix[12], op->matrix[13]);
        cm.row3 = simd_make_float4(op->matrix[15], op->matrix[16], op->matrix[17], op->matrix[18]);
        cm.bias = simd_make_float4(op->matrix[4],  op->matrix[9],  op->matrix[14], op->matrix[19]);
        if (src->aster_format == ASTER_2D_FMT_XRGB8888) cm.flags |= 1u;
        if (dst->aster_format == ASTER_2D_FMT_XRGB8888) cm.flags |= 2u;

        bool exact_1to1 = (op->src_rect.width == op->dst_rect.width && op->src_rect.height == op->dst_rect.height);
        [enc setRenderPipelineState:pso];
        [enc setScissorRect:scissor];
        [enc setVertexBytes:verts length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentBytes:&cm length:sizeof(cm) atIndex:1];
        [enc setFragmentTexture:src->texture atIndex:0];
        [enc setFragmentSamplerState:(exact_1to1 ? drv->sampler_nearest : drv->sampler_linear) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        commit_if_not_batched(drv);
        return ASTER_OK;
    }
}

static AsterStatus cb_persp_blit(void *ctx, const Aster2DPerspBlitOp *op)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !op) return ASTER_INVALID;
        if (!op->src_rect.width || !op->src_rect.height) return ASTER_OK;
        MetalSurfaceHandle *src = unwrap_surface(op->src);
        MetalSurfaceHandle *dst = unwrap_surface(op->dst);
        if (!src || !dst) return ASTER_UNSUPPORTED;

        MTLScissorRect scissor;
        if (!compute_scissor(dst->width, dst->height, op->clip, &scissor)) return ASTER_OK;
        id<MTLRenderPipelineState> pso = get_pipeline(drv, SHADER_PERSP_BLIT, op->blend, dst->mtl_format);
        if (!pso) return ASTER_UNSUPPORTED;

        ensure_surface_for_gpu(src);
        ensure_surface_for_gpu(dst);

        id<MTLRenderCommandEncoder> enc = ensure_render_encoder(drv, dst->texture);
        if (!enc) return ASTER_IO;

        float inv_sw = 1.0f / (float)src->width;
        float inv_sh = 1.0f / (float)src->height;
        float su0 = (float)op->src_rect.x * inv_sw;
        float sv0 = (float)op->src_rect.y * inv_sh;
        float su1 = (float)(op->src_rect.x + op->src_rect.width) * inv_sw;
        float sv1 = (float)(op->src_rect.y + op->src_rect.height) * inv_sh;

        PerspVertexIn verts[4] = {
            { { op->dst_xy[0], op->dst_xy[1] }, { su0, sv0 }, op->dst_w[0], 0.0f },
            { { op->dst_xy[2], op->dst_xy[3] }, { su1, sv0 }, op->dst_w[1], 0.0f },
            { { op->dst_xy[4], op->dst_xy[5] }, { su0, sv1 }, op->dst_w[2], 0.0f },
            { { op->dst_xy[6], op->dst_xy[7] }, { su1, sv1 }, op->dst_w[3], 0.0f },
        };

        DrawUniforms u;
        memset(&u, 0, sizeof(u));
        u.inv_dst_size = simd_make_float2(1.0f / (float)dst->width, 1.0f / (float)dst->height);
        u.uv_min = simd_make_float2(su0 + 0.5f * inv_sw, sv0 + 0.5f * inv_sh);
        u.uv_max = simd_make_float2(su1 - 0.5f * inv_sw, sv1 - 0.5f * inv_sh);
        if (u.uv_min.x > u.uv_max.x) u.uv_min.x = u.uv_max.x = 0.5f * (su0 + su1);
        if (u.uv_min.y > u.uv_max.y) u.uv_min.y = u.uv_max.y = 0.5f * (sv0 + sv1);
        u.global_alpha = (float)op->global_alpha / 255.0f;
        if (src->aster_format == ASTER_2D_FMT_XRGB8888) u.flags |= 1u;
        else if (src->aster_format == ASTER_2D_FMT_ARGB8888_STRAIGHT) u.flags |= 2u;
        if (dst->aster_format == ASTER_2D_FMT_XRGB8888 && op->blend == ASTER_2D_BLEND_SRC) u.flags |= 4u;

        id<MTLSamplerState> samp = (op->sampling == ASTER_IMAGE_NEAREST) ? drv->sampler_nearest : drv->sampler_linear;
        [enc setRenderPipelineState:pso];
        [enc setScissorRect:scissor];
        [enc setVertexBytes:verts length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:src->texture atIndex:0];
        [enc setFragmentSamplerState:samp atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        commit_if_not_batched(drv);
        return ASTER_OK;
    }
}

static AsterStatus cb_present(void *ctx, const Aster2DPresentOp *op)
{
    @autoreleasepool {
        AsterMacosAcc2D *drv = (AsterMacosAcc2D *)ctx;
        if (!drv || !op || !op->src) return ASTER_INVALID;
        if (!drv->metal_layer) return ASTER_UNSUPPORTED;

        MetalSurfaceHandle *src = unwrap_surface(op->src);
        if (!src) return ASTER_UNSUPPORTED;

        ensure_surface_for_gpu(src);
        end_active_render_encoder(drv);

        id<CAMetalDrawable> drawable = [drv->metal_layer nextDrawable];
        if (!drawable) return ASTER_BUSY;

        id<MTLTexture> dst_tex = drawable.texture;
        id<MTLRenderPipelineState> pso = get_pipeline(drv, SHADER_BLIT, ASTER_2D_BLEND_SRC, dst_tex.pixelFormat);
        if (!pso) return ASTER_UNSUPPORTED;

        id<MTLCommandBuffer> cb = ensure_command_buffer(drv);
        if (!cb) return ASTER_IO;

        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = dst_tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        if (!enc) return ASTER_IO;

        MTLViewport vp = { 0.0, 0.0, (double)dst_tex.width, (double)dst_tex.height, 0.0, 1.0 };
        [enc setViewport:vp];

        VertexIn verts[4] = {
            { { 0.0f, 0.0f },                           { 0.0f, 0.0f } },
            { { (float)dst_tex.width, 0.0f },           { 1.0f, 0.0f } },
            { { 0.0f, (float)dst_tex.height },          { 0.0f, 1.0f } },
            { { (float)dst_tex.width, (float)dst_tex.height }, { 1.0f, 1.0f } },
        };

        DrawUniforms u;
        memset(&u, 0, sizeof(u));
        u.inv_dst_size = simd_make_float2(1.0f / (float)dst_tex.width, 1.0f / (float)dst_tex.height);
        u.uv_min = simd_make_float2(0.0f, 0.0f);
        u.uv_max = simd_make_float2(1.0f, 1.0f);
        u.global_alpha = 1.0f;
        u.flags = 4u; /* Force opaque alpha on scanout target */

        bool exact_1to1 = (src->width == dst_tex.width && src->height == dst_tex.height);
        [enc setRenderPipelineState:pso];
        [enc setVertexBytes:verts length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:src->texture atIndex:0];
        [enc setFragmentSamplerState:(exact_1to1 ? drv->sampler_nearest : drv->sampler_linear) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [enc endEncoding];

        [cb presentDrawable:drawable];
        drv->cmd_buf = nil;
        drv->in_batch = false;
        [cb commit];
        drv->last_submitted = cb;
        if (op->wait_vsync) {
            [cb waitUntilCompleted];
            drv->last_submitted = nil;
        }
        return ASTER_OK;
    }
}

/* ---------------- Public C API ---------------- */

void aster_macos_acc2d_config_init(AsterMacosAcc2DConfig *config)
{
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->min_fill_area_px = 4096u;
    config->min_blit_area_px = 2048u;
    config->min_blend_area_px = 1024u;
    config->prefer_low_power_device = false;
}

AsterMacosAcc2D *aster_macos_acc2d_create(const AsterMacosAcc2DConfig *config)
{
    @autoreleasepool {
        AsterMacosAcc2DConfig cfg;
        if (config) {
            cfg = *config;
        } else {
            aster_macos_acc2d_config_init(&cfg);
        }

        id<MTLDevice> dev = nil;
        if (cfg.prefer_low_power_device) {
            NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
            for (id<MTLDevice> candidate in devices) {
                if (candidate.isLowPower) {
                    dev = candidate;
                    break;
                }
            }
        }
        if (!dev) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (!dev) return NULL;

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return NULL;

        NSString *src = [NSString stringWithUTF8String:kAsterMacosAcc2DMetalSource];
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            NSLog(@"[aster-macos-acc2d] MSL compile error: %@", err);
            return NULL;
        }

        id<MTLFunction> fn_vert = [lib newFunctionWithName:@"aster_2d_vert"];
        id<MTLFunction> fn_vert_persp = [lib newFunctionWithName:@"aster_2d_vert_persp"];
        id<MTLFunction> fn_vert_mask_blit = [lib newFunctionWithName:@"aster_2d_vert_mask_blit"];
        id<MTLFunction> fn_solid = [lib newFunctionWithName:@"aster_2d_frag_solid"];
        id<MTLFunction> fn_blit = [lib newFunctionWithName:@"aster_2d_frag_blit"];
        id<MTLFunction> fn_mask = [lib newFunctionWithName:@"aster_2d_frag_mask"];
        id<MTLFunction> fn_mask_blit = [lib newFunctionWithName:@"aster_2d_frag_mask_blit"];
        id<MTLFunction> fn_color_matrix = [lib newFunctionWithName:@"aster_2d_frag_color_matrix"];
        id<MTLFunction> fn_blur_h = [lib newFunctionWithName:@"aster_2d_blur_h"];
        id<MTLFunction> fn_blur_v = [lib newFunctionWithName:@"aster_2d_blur_v"];
        if (!fn_vert || !fn_vert_persp || !fn_vert_mask_blit || !fn_solid || !fn_blit ||
            !fn_mask || !fn_mask_blit || !fn_color_matrix || !fn_blur_h || !fn_blur_v) {
            return NULL;
        }

        id<MTLComputePipelineState> blur_h_pso = [dev newComputePipelineStateWithFunction:fn_blur_h error:&err];
        id<MTLComputePipelineState> blur_v_pso = [dev newComputePipelineStateWithFunction:fn_blur_v error:&err];
        if (!blur_h_pso || !blur_v_pso) return NULL;

        MTLSamplerDescriptor *sd_near = [[MTLSamplerDescriptor alloc] init];
        sd_near.minFilter = MTLSamplerMinMagFilterNearest;
        sd_near.magFilter = MTLSamplerMinMagFilterNearest;
        sd_near.sAddressMode = MTLSamplerAddressModeClampToEdge;
        sd_near.tAddressMode = MTLSamplerAddressModeClampToEdge;
        id<MTLSamplerState> samp_near = [dev newSamplerStateWithDescriptor:sd_near];

        MTLSamplerDescriptor *sd_lin = [[MTLSamplerDescriptor alloc] init];
        sd_lin.minFilter = MTLSamplerMinMagFilterLinear;
        sd_lin.magFilter = MTLSamplerMinMagFilterLinear;
        sd_lin.sAddressMode = MTLSamplerAddressModeClampToEdge;
        sd_lin.tAddressMode = MTLSamplerAddressModeClampToEdge;
        id<MTLSamplerState> samp_lin = [dev newSamplerStateWithDescriptor:sd_lin];
        if (!samp_near || !samp_lin) return NULL;

        AsterMacosAcc2D *drv = new AsterMacosAcc2D();
        if (!drv) return NULL;
        memset(drv->pipelines, 0, sizeof(drv->pipelines));
        drv->device = dev;
        drv->queue = queue;
        drv->library = lib;
        drv->fn_vert = fn_vert;
        drv->fn_vert_persp = fn_vert_persp;
        drv->fn_vert_mask_blit = fn_vert_mask_blit;
        drv->fn_frag[SHADER_SOLID] = fn_solid;
        drv->fn_frag[SHADER_BLIT] = fn_blit;
        drv->fn_frag[SHADER_MASK] = fn_mask;
        drv->fn_frag[SHADER_MASK_BLIT] = fn_mask_blit;
        drv->fn_frag[SHADER_COLOR_MATRIX] = fn_color_matrix;
        drv->fn_frag[SHADER_PERSP_BLIT] = fn_blit;
        drv->blur_h_pso = blur_h_pso;
        drv->blur_v_pso = blur_v_pso;
        drv->sampler_nearest = samp_near;
        drv->sampler_linear = samp_lin;
        drv->blur_tmp_tex = nil;
        drv->blur_tmp_w = 0;
        drv->blur_tmp_h = 0;
        drv->cmd_buf = nil;
        drv->render_enc = nil;
        drv->render_dst_tex = nil;
        drv->last_submitted = nil;
        drv->in_batch = false;
        drv->metal_layer = nil;
        drv->config = cfg;
        drv->unified_memory = (bool)dev.hasUnifiedMemory;
        drv->live_bytes = 0;
        drv->peak_bytes = 0;

        const char *name = dev.name.UTF8String;
        if (name) {
            snprintf(drv->device_name, sizeof(drv->device_name), "macos-metal:%s", name);
        } else {
            snprintf(drv->device_name, sizeof(drv->device_name), "macos-metal-iosurface");
        }
        return drv;
    }
}

void aster_macos_acc2d_destroy(AsterMacosAcc2D *drv)
{
    if (!drv) return;
    @autoreleasepool {
        wait_all_gpu(drv);
        drv->metal_layer = nil;
        delete drv;
    }
}

Aster2DAccelerator aster_macos_acc2d_accelerator(AsterMacosAcc2D *drv)
{
    Aster2DAccelerator acc;
    memset(&acc, 0, sizeof(acc));
    acc.abi_version = ASTER_ACC2D_ABI_VERSION;
    acc.struct_size = sizeof(acc);
    acc.context = drv;
    acc.query_caps = cb_query_caps;
    acc.alloc_surface = cb_alloc_surface;
    acc.free_surface = cb_free_surface;
    acc.sync_for_hw = cb_sync_for_hw;
    acc.sync_for_cpu = cb_sync_for_cpu;
    acc.begin_batch = cb_begin_batch;
    acc.submit_batch = cb_submit_batch;
    acc.wait = cb_wait;
    acc.fill_rect = cb_fill_rect;
    acc.blit = cb_blit;
    acc.mask_fill = cb_mask_fill;
    acc.blur = cb_blur;
    acc.present = cb_present;
    acc.mask_blit = cb_mask_blit;
    acc.color_matrix = cb_color_matrix;
    acc.persp_blit = cb_persp_blit;
    return acc;
}

const char *aster_macos_acc2d_device_name(const AsterMacosAcc2D *drv)
{
    return drv ? drv->device_name : NULL;
}

bool aster_macos_acc2d_has_unified_memory(const AsterMacosAcc2D *drv)
{
    return drv ? drv->unified_memory : false;
}

void *aster_macos_acc2d_mtl_device(const AsterMacosAcc2D *drv)
{
    return drv ? (__bridge void *)drv->device : NULL;
}

void aster_macos_acc2d_set_metal_layer(AsterMacosAcc2D *drv, void *ca_metal_layer)
{
    if (!drv) return;
    CAMetalLayer *layer = (__bridge CAMetalLayer *)ca_metal_layer;
    drv->metal_layer = layer;
    if (layer) {
        if (!layer.device) {
            layer.device = drv->device;
        }
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = YES;
    }
}

void *aster_macos_acc2d_surface_iosurface(const Aster2DSurface *surface)
{
    MetalSurfaceHandle *h = unwrap_surface(surface);
    return h ? (void *)h->io_surface : NULL;
}

AsterStatus aster_macos_acc2d_alloc_surface(AsterMacosAcc2D *drv,
                                            uint32_t width,
                                            uint32_t height,
                                            Aster2DPixelFormat format,
                                            uint32_t usage,
                                            Aster2DSurface *out_surface)
{
    return cb_alloc_surface(drv, width, height, format, usage, out_surface);
}

void aster_macos_acc2d_free_surface(AsterMacosAcc2D *drv, Aster2DSurface *surface)
{
    cb_free_surface(drv, surface);
}

AsterStatus aster_macos_acc2d_present_surface(AsterMacosAcc2D *drv,
                                              const Aster2DSurface *surface,
                                              bool wait_vsync)
{
    Aster2DPresentOp op;
    memset(&op, 0, sizeof(op));
    op.src = surface;
    op.wait_vsync = wait_vsync;
    return cb_present(drv, &op);
}

size_t aster_macos_acc2d_live_surface_bytes(const AsterMacosAcc2D *drv)
{
    return drv ? drv->live_bytes : 0u;
}

size_t aster_macos_acc2d_peak_surface_bytes(const AsterMacosAcc2D *drv)
{
    return drv ? drv->peak_bytes : 0u;
}
