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

Noise2Noise remains the strongest method in this proxy setup, with the best reported validation PSNR and SSIM against cleanProxy. The baseline is a useful reference, while the refreshed MERLIN block-noise run now shows the self-supervised blind-spot idea more convincingly and improves substantially over the earlier MERLIN release.

## What I Learned

- deterministic eval corruption is important when comparing proxy-supervised and self-supervised denoisers fairly
- public intensity-only SAR JPG can still support a credible denoising comparison project, as long as the cleanProxy limitation is stated honestly
- small shared utilities make notebooks feel like a real project quickly without a heavy refactor
- for MERLIN-style demos, the exact masking and replacement strategy matters a lot for both perceived sharpness and proxy metrics

## Next Steps

- rerun baseline and Noise2Noise only if you want a fully same-day artifact refresh
- try larger blind-spot ablations only if you are comfortable trading compute time for extra experimentation
- add a compact experiment registry or leaderboard summary once more scripted runs are completed
