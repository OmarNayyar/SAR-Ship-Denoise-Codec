# Day 1 Results: Baseline Proxy-Supervised Denoiser

## Setup

- Dataset: HRSID_JPG intensity-only JPG patches
- Task: synthetic corruption `A -> cleanProxy`
- Patch: 192
- Batch: 4
- Epochs: 2
- Steps/epoch: 300
- Model: `SmallUNet(base=32)`
- Seed: 1337

## Metrics

| Epoch | train_loss | val_loss | val PSNR vs cleanProxy | val SSIM vs cleanProxy |
|---:|---:|---:|---:|---:|
| 1 | 0.00151 | 0.00109 | 19.97 | 0.533 |
| 2 | 0.00100 | 0.00092 | 21.00 | 0.549 |

## Notes

- The original JPG patch is treated as a cleanProxy target rather than true clean SAR ground truth.
- This is a useful baseline for comparison, but it is still a proxy-supervised denoising setup.
