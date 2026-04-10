# GitHub Release Note

First public release of `SAR-Ship-Denoise-Codec`: a public-data-only, CPU-friendly comparison of three SAR denoising strategies on intensity-only HRSID JPG patches.

## Highlights

- Reproducible training scripts for `baseline`, `n2n`, and `merlinmask`
- Standardized run naming, artifact outputs, best-checkpoint export, and cleanup tooling
- Streamlit demo with `Compare all 3`, deterministic sampling, and new ship-focused raw crop mode
- Screenshot pack with TensorBoard charts and ship-centered comparison panels for reports and social posts

## Best Release Metrics

- `baseline`: `23.66` PSNR / `0.834` SSIM
- `n2n`: `23.66` PSNR / `0.834` SSIM
- `merlinmask`: `18.84` PSNR / `0.474` SSIM

## Notes

- Metrics are reported against a proxy clean target, not true clean SAR ground truth.
- The repo is intentionally lightweight and CPU-first for reproducibility and portfolio use.
