# Final Summary

## Objective

Build a CV-safe, public-data-only repo that compares three denoising strategies on intensity-only HRSID JPG patches and is easy for a recruiter or teammate to run on a CPU laptop.

## What Was Built

- reproducible config dataclasses for training, corruption, and masking
- script entry points for baseline, Noise2Noise, and MERLIN-style masked training
- standardized artifacts for TensorBoard, checkpoints, figures, and JSON metrics
- inference helpers for loading checkpoints and running deterministic eval corruption
- a Streamlit demo for checkpoint selection and side-by-side visual comparison
- refreshed repo docs, license, citation metadata, and Windows convenience runner

## What Worked Best

Noise2Noise remains the strongest method in this proxy setup, with the best reported validation PSNR and SSIM against cleanProxy. The baseline is a useful reference, while MERLIN-masked shows the self-supervised blind-spot idea clearly but lags behind Noise2Noise with the current short CPU budget.

## What I Learned

- deterministic eval corruption is important when comparing proxy-supervised and self-supervised denoisers fairly
- public intensity-only SAR JPG can still support a credible denoising comparison project, as long as the cleanProxy limitation is stated honestly
- small shared utilities make notebooks feel like a real project quickly without a heavy refactor

## Next Steps

- rerun all three scripts under the new standardized run names to refresh local artifacts
- tune MERLIN masking strategy with block masks, replacement noise, or longer training
- add a compact experiment registry or leaderboard summary once more scripted runs are completed
