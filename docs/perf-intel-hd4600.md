# Sprocket on a PC without a DX12 or Vulkan driver

Test PC: Intel i5-4590 (4 cores, no hyperthreading), Intel HD 4600 (driver 20.19.15.5144), 16 GB DDR3, ffmpeg 8.1.2.
Scene: `first-minute/scene_v2.json`, 1920x1080, 30 fps, 52.4 s, 1572 frames, 234 nodes. Its clips are H.264 High 4:4:4, which Quick Sync can't decode, so they decode on the CPU.

## Result

| Build | Total | Render fps |
|---|---|---|
| Before: DX12 on Microsoft Basic Render Driver (WARP, a CPU rasterizer) | 1671.5 s | 0.9 |
| OpenGL on the HD 4600, RGBA readback | 94.4 s | 17 |
| + NV12 output, YUV planes sampled in the shader, 5-frame readback ring | ~49 s | 32 |
| + specialized fragment shaders per batch, grade folded into the layers below | 41.3 s | 39 |

Speedup: 40.5x. The output matches the WARP render at SSIM 0.991 and PSNR 45 dB (measured with film grain turned off, since grain is random per run).

## Why 100x isn't reachable on this PC

100x means 16.7 s for the whole scene. These runs do no rendering at all, only the clip decodes and the encode running together, the way a render runs them:

| Floor test | Time |
|---|---|
| decode + `h264_qsv` preset faster | 18.35 s |
| decode + `h264_qsv` preset veryfast | 17.88 s |
| decode + `libx264` ultrafast | 18.02 s |
| decode + two parallel `h264_qsv` sessions | 17.16 s |

Every floor is above 16.7 s, so even a renderer that took zero time would top out around 91x to 97x. On their own, decoding takes 10.7 s and Quick Sync tops out at about 135 to 140 fps across sessions (13 to 14 s).

## Where the remaining time goes

The render is GPU-bound. Rendering and Quick Sync encoding share the same iGPU, so their costs add up.

- One blended full-screen textured layer costs about 1.65 ms of fill on the HD 4600.
- Per frame, the GPU spends about 8 ms on scene passes, 5.3 ms on uploads and readback, and 1.6 ms on NV12 conversion. Quick Sync adds about 8 ms on the same GPU.
- That puts the practical ceiling near 1572 x 18 ms, about 28 s, or roughly 60x.

Ablations on a 10 s cut, in render fps:

| Change | fps |
|---|---|
| Normal render | 40.9 |
| Skip the heaviest layer | 46.7 |
| Skip all scene passes | 57.7 |
| Skip all scene passes and encoding | 71.3 |

Switching the encoder doesn't help. A full render with `libx264` ultrafast took 44.3 s, and `h264_qsv` veryfast took 42 s.

## What would still help

Source clips in 4:2:0 instead of 4:4:4. Software decode CPU time drops by about 32%, or `h264_qsv` can decode them at about 310 fps, which frees CPU time for everything else.

## What changed in Sprocket

- Adapter selection keeps DX12 and Vulkan first, so machines with real drivers behave exactly as before. When those backends only offer a software adapter, Sprocket tries OpenGL. `SPROCKET_BACKEND=dx12|vulkan|gl` forces one.
- Graph scenes decode 4:2:0 and 4:4:4 clips to planar YUV and sample the planes in the shader using the clip's own matrix and range.
- The final frame is converted to NV12 on the GPU (BT.601 limited, the same as ffmpeg's default for untagged input), which cuts readback by 62%.
- Readback goes through a ring of 5 buffers, and the copy out of write-combined mapped memory uses SSE4.1 streaming loads, about 7x faster than `memcpy`.
- The fragment shader is split into specialized entry points chosen per batch, so simple quads skip the blur and tiling paths.
- A grade layer drawn straight onto the canvas folds into the instances below it, saving a full-screen pass.
- Escape hatches: `SPROCKET_RGBA_OUT=1`, `SPROCKET_RGBA_DECODE=1`, `SPROCKET_NO_GRADE_FOLD=1`.
