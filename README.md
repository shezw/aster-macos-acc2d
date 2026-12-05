<!--
    aster-macos-acc2d
    README.md | 2026-12-05
    @link    : https://shezw.com
    @author  : shezw
    @email   : hello@shezw.com
-->

# aster-macos-acc2d

macOS Apple Metal + `IOSurface` 2D hardware acceleration provider implementing Aster's vendor-neutral `acc2d` ABI (`ASTER_ACC2D_ABI_VERSION = 1`).

## Design Highlights

- **Pure C11 public ABI**: [include/aster_macos_acc2d.h](include/aster_macos_acc2d.h) exposes zero Objective-C / Metal types so C, C++, Swift, and Rust hosts can link cleanly.
- **`IOSurface`-backed `MTLTexture` surfaces**: Every allocated `Aster2DSurface` is backed by a single `IOSurface` shared between CPU (`vaddr` for Cairo/ThorVG/FreeType fallback) and Metal GPU (`MTLTexture`) with zero hidden per-op copies.
  - `sync_for_hw()` unlocks the `IOSurface` before GPU access; `sync_for_cpu()` waits for pending GPU work and re-locks the `IOSurface` before CPU access.
  - Conditional compile hook `ASTER_MACOS_ACC2D_APPLE_SILICON_FAST` is reserved for future Apple Silicon UMA fast-path tuning without changing the public ABI.
- **Batched Metal command encoding**: `begin_batch()` / `submit_batch()` / `wait()` coalesce consecutive 2D primitives on the same target into a single `MTLRenderCommandEncoder` and `MTLCommandBuffer`.
- **Full v1 primitive coverage**:
  - `fill_rect` (opaque `SRC`, translucent `SRC_OVER`, Porter-Duff modes, scissor clip)
  - `blit` (1:1 copy, format conversion, premultiplied & straight `SRC_OVER`, `global_alpha` / `multi_alpha`, nearest & bilinear scaling, 90°/180°/270° rotation, H/V mirror, 2D affine matrix, scissor clip)
  - `mask_fill` (`A8` coverage mask modulated by straight RGBA color)
  - `blur` (2-pass separable Gaussian blur via Metal compute shaders)
  - `present` (direct GPU blit to a bound `CAMetalLayer` drawable)

## Build & Verify

```sh
cmake -S . -B build -DASTER_ROOT=../Aster
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

## Integration

Link target `aster_macos_acc2d` via `add_subdirectory(...)` and attach the vtable to an `AsterView` or `AsterGraphics`:

```c
AsterMacosAcc2D *drv = aster_macos_acc2d_create(NULL);
Aster2DAccelerator accel = aster_macos_acc2d_accelerator(drv);
aster_view_set_accelerator(view, &accel);
```
