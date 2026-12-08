# Wan2.2 TI2V-5B on Ascend 910B3 with merged MindIE-SD Sol-Attn

The merged provider reduced the generation request from 439.30 s to 266.90 s (1.65×). DiT speedup was 1.74×. Mean frame PSNR and SSIM were 21.37 dB and 0.8200.

Complete · 13/13 timed cases processed. Model and inference settings match the original Draft PR. Each row uses its own process and a single measured request after warm-up. All timings and raw quality comparisons use physical NPU 6. Timing samples exclude any run with observed co-tenancy. The initial Flash occupancy sampling began during denoising.

Omni integration commit `5cdb2dd422b2f4ade84e45efc07b2272bfae1903`. MindIE-SD commit `3ec1e2ba4ddbf35a06c280c3bb3c4829df2d253e`. Timed wheel SHA-256 `ffc742eb821085200439cfeb66477a199a39d1051dca130cd107ef18eb19f74e`.

1280 × 704, 121 frames, 24 fps, 50 UniPC steps, CFG 5, flow shift 5, seed 1024, BF16, eager, tiled VAE. Red sports car prompt in [run metadata](environment.json). Sol uses diagonal thresholding, tau 1.0, one initial dense layer. Speedup uses the same Flash request in every row. PSNR and SSIM are frame means over pre-encoding FP32 RGB.

| Configuration | DiT (s) | Request (s) | Request speedup | PSNR (dB) | SSIM | Sol calls / 3000 | Pooled in Sol | Pooled overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Flash reference](flash.metrics.json) | 401.60 | 439.30 | 1.000× | — | — | 0 | — | 0.00% |
| [Sol, 4 initial dense steps (default)](d04.metrics.json) | 230.65 | 266.90 | 1.646× | 21.37 | 0.8200 | [2668](r04.done.json) | 68.97% | 61.34% |
| [Sol, 0 initial dense steps](d00.metrics.json) | 214.25 | 251.44 | 1.747× | 13.54 | 0.6390 | [2900](r00.done.json) | 69.76% | 67.44% |
| [Sol, 5 initial dense steps](d05.metrics.json) | 234.38 | 271.07 | 1.621× | 23.03 | 0.8366 | [2610](r05.done.json) | 68.97% | 60.01% |
| [Sol, 10 initial dense steps](d10.metrics.json) | 253.09 | 289.80 | 1.516× | 26.48 | 0.9042 | [2320](r10.done.json) | 68.91% | 53.29% |
| [Sol, 15 initial dense steps](d15.metrics.json) | 271.82 | 309.79 | 1.418× | 30.61 | 0.9479 | [2030](r15.done.json) | 68.91% | 46.63% |
| [Sol, 20 initial dense steps](d20.metrics.json) | 290.19 | 326.82 | 1.344× | 33.14 | 0.9668 | [1740](r20.done.json) | 68.92% | 39.97% |
| [Sol, 25 initial dense steps](d25.metrics.json) | 308.96 | 345.58 | 1.271× | 35.38 | 0.9764 | [1450](r25.done.json) | 68.92% | 33.31% |
| [Sol, 30 initial dense steps](d30.metrics.json) | 327.41 | 366.04 | 1.200× | 37.32 | 0.9819 | [1160](r30.done.json) | 68.91% | 26.64% |
| [Sol, 35 initial dense steps](d35.metrics.json) | 345.89 | 383.01 | 1.147× | 39.38 | 0.9864 | [870](r35.done.json) | 68.88% | 19.98% |
| [Sol, 40 initial dense steps](d40.metrics.json) | 364.84 | 402.39 | 1.092× | 41.43 | 0.9899 | [580](r40.done.json) | 68.85% | 13.31% |
| [Sol, 45 initial dense steps](d45.metrics.json) | 383.53 | 420.21 | 1.045× | 43.77 | 0.9930 | [290](r45.done.json) | 68.80% | 6.65% |
| [Sol, 50 initial dense steps (full dense)](d50.metrics.json) | 403.30 | 442.16 | 0.994× | ∞ | 1.0000 | [0](r50.done.json) | — | 0.00% |

Stage timings (weights, text encoding, DiT, denoising loop, VAE, request, MP4, process launch to MP4) are in each case’s `*.metrics.json`. Independent runs on card 1 capture the actual fused kernel route counts. Only the diagnostic host binding retains the workspace for reading. We validate two controlled patterns including the full 27,280-token case and check decoded diagnostic videos against timed outputs. Percentage denominators use valid 128-query × 64-key block pairs. Flash-only calls contribute zero pooled pairs.

Occupancy polling detected other NPU processes during two attempts each at 20 and 25 initial dense steps. The table uses the replacement runs with no observed co-tenancy.

## 50-step stage timings

| Stage | Flash (s) | Default Sol (s) | Full dense (s) |
|---|---:|---:|---:|
| Weight loading | 41.540 | 42.906 | 36.795 |
| Prompt and negative prompt | 0.139 | 0.139 | 0.138 |
| DiT (100 forwards) | 401.603 | 230.654 | 403.304 |
| Denoising loop, including DiT | 401.969 | 231.045 | 403.715 |
| VAE decode | 30.083 | 30.194 | 30.199 |
| Warmed generation request | 439.299 | 266.900 | 442.164 |
| MP4 export | 6.488 | 6.058 | 6.082 |
| Launch through MP4, including warm-up | 573.428 | 403.429 | 572.149 |

These intervals overlap. Request speedup excludes model loading, warm-up and MP4 export. The full-dense run routes all 3,000 self-attention calls through Flash, with zero Morton reorders.

All three generated outputs contain 121 frames at 24 fps (5.04 s). [Flash](flash.mp4) · [Default Sol](d04.mp4) · [Full dense](d50.mp4)

[Frame comparison](frame-comparison.png) · [Videos side by side, Flash left](flash-vs-sol.mp4)

## Functional validation at the measured integration revision

| Test | Result |
|---|---:|
| Configuration, selector, scheduling and Wan unit tests | 277 passed |
| Real two-step sparse generation | 1 passed |
| Missing-provider fallback versus Flash | 1 passed |
| Upstream numerical operator cases | 5 passed |

[Sweep plot](dense-steps.png) · [CSV](results.csv) · [Per-case results](complete.json) · [Environment, prompt and wheel hash](environment.json)

## Final PR head verification

An independent pair of 50-step requests and the functional regression suite ran on the PR candidate. [Timings, quality and test summaries](final-head/verification.json) · [Flash video](final-head/flash.mp4) · [Default Sol video](final-head/d04.mp4)
