# Day 2 Results: Noise2Noise Proxy Training

## Setup

- Dataset: HRSID_JPG intensity-only JPG patches
- Task: independent synthetic corruptions `A -> B`
- Validation target: cleanProxy using deterministic `A_eval`
- Model: `SmallUNet(base=32)`
- Seed: 1337

## Metrics

| Run | Patch | Train / Val patches | Steps/epoch | val PSNR vs cleanProxy | val SSIM vs cleanProxy | val_loss | time/epoch (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Day 1 reference) | 192 | 6000 / 1500 | 300 | 21.00 | 0.549 | 0.00092 | ~300 |
| Noise2Noise (quality) | 192 | 6000 / 1500 | 300 | 25.01 | 0.831 | 0.00126 | ~199 |
| Noise2Noise (fast) | 128 | 6000 / 1500 | 300 | 23.44 | 0.828 | 0.00128 | ~92 |

## Notes

- Noise2Noise is the strongest method so far in this proxy-clean setup.
- The 128 patch run is mainly there to show the CPU-friendly tradeoff between runtime and quality.
