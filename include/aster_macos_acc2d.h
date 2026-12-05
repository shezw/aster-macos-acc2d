/*
 * aster-macos-acc2d
 * Pure C11 public API for macOS Metal + IOSurface 2D accelerator | 2026-12-05
 * @link    : https://shezw.com
 * @author  : shezw
 * @email   : hello@shezw.com
 */
#ifndef ASTER_MACOS_ACC2D_H
#define ASTER_MACOS_ACC2D_H

#include "aster/acc2d.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AsterMacosAcc2D AsterMacosAcc2D;

typedef struct {
    /* Optional memory ceiling for allocated IOSurfaces (0 = unlimited). */
    size_t surface_budget_bytes;
    /* Optional custom dispatch thresholds (0 = tuned macOS defaults). */
    uint32_t min_fill_area_px;
    uint32_t min_blit_area_px;
    uint32_t min_blend_area_px;
    /* Prefer low-power integrated GPU on multi-GPU Intel Macs when true. */
    bool prefer_low_power_device;
} AsterMacosAcc2DConfig;

/* Initialize configuration with recommended defaults. */
void aster_macos_acc2d_config_init(AsterMacosAcc2DConfig *config);

/* Create a Metal + IOSurface accelerator context. Passing NULL uses defaults.
 * Returns NULL if no Metal device is available or shader compilation fails. */
AsterMacosAcc2D *aster_macos_acc2d_create(const AsterMacosAcc2DConfig *config);

/* Wait for pending GPU commands and release all Metal/driver resources.
 * All Aster2DSurface handles allocated from this driver must be freed first. */
void aster_macos_acc2d_destroy(AsterMacosAcc2D *drv);

/* Return the Aster v1 accelerator vtable bound to this driver instance. */
Aster2DAccelerator aster_macos_acc2d_accelerator(AsterMacosAcc2D *drv);

/* Query human-readable Metal device name (UTF-8, owned by drv). */
const char *aster_macos_acc2d_device_name(const AsterMacosAcc2D *drv);

/* Return true when running on Apple Silicon unified memory architecture. */
bool aster_macos_acc2d_has_unified_memory(const AsterMacosAcc2D *drv);

/* Retrieve underlying id<MTLDevice> (as opaque void*) for sharing across
 * CAMetalLayer hosts without forcing callers to include Objective-C headers. */
void *aster_macos_acc2d_mtl_device(const AsterMacosAcc2D *drv);

/* Bind or detach a CAMetalLayer* (passed as opaque void*) used by present().
 * Passing NULL detaches the layer. The caller retains ownership of the layer. */
void aster_macos_acc2d_set_metal_layer(AsterMacosAcc2D *drv, void *ca_metal_layer);

/* Return the backing IOSurfaceRef (as opaque void*) for an allocated surface,
 * or NULL if the surface does not belong to this driver. */
void *aster_macos_acc2d_surface_iosurface(const Aster2DSurface *surface);

/* Direct convenience helper: allocate an IOSurface-backed render target. */
AsterStatus aster_macos_acc2d_alloc_surface(AsterMacosAcc2D *drv,
                                            uint32_t width,
                                            uint32_t height,
                                            Aster2DPixelFormat format,
                                            uint32_t usage,
                                            Aster2DSurface *out_surface);

/* Direct convenience helper: free an allocated surface. */
void aster_macos_acc2d_free_surface(AsterMacosAcc2D *drv, Aster2DSurface *surface);

/* Direct convenience helper: present a composited surface to the bound CAMetalLayer. */
AsterStatus aster_macos_acc2d_present_surface(AsterMacosAcc2D *drv,
                                              const Aster2DSurface *surface,
                                              bool wait_vsync);

/* Query live and peak IOSurface backing bytes allocated by this driver. */
size_t aster_macos_acc2d_live_surface_bytes(const AsterMacosAcc2D *drv);
size_t aster_macos_acc2d_peak_surface_bytes(const AsterMacosAcc2D *drv);

#ifdef __cplusplus
}
#endif

#endif /* ASTER_MACOS_ACC2D_H */
