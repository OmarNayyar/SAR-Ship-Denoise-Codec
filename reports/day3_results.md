# Day 3 Results: MERLIN-inspired Masked Self-Supervision

## Setup

- Dataset: HRSID_JPG intensity-only JPG patches
- Patch: 128
- Batch: 4
- Epochs: 20
- Steps/epoch: 300
- Seed: 1337
- Device: CPU-only
- Validation target: cleanProxy patch

## Method

The refreshed MERLIN-style path uses masked self-supervision on synthetic corruption `A`:

- sample a cleanProxy patch
- generate one corruption `A`
- sample a deterministic block mask `M`
- replace masked regions with noisy perturbations of the masked content
- predict `pred = f(A_masked)`
- compute masked loss only on locations where `M == 1`

Final release mask configuration:

- `mode = block`
- `block_size = 8`
- `num_blocks = 8`
- `replace = noise`
- `noise_sigma = 0.10`

Evaluation remains comparable to the other methods:

- build deterministic `A_eval`
- build deterministic `A_eval_masked`
- run `pred(A_eval_masked)`
- report PSNR / SSIM against cleanProxy

## Key Metrics

The current GitHub-ready MERLIN release run is:

- `20260411_merlinmask_p128_b4_e20_s300_seed1337`

Best epoch for that release run:

| Run id | Best epoch | val_loss | val PSNR vs cleanProxy | val SSIM vs cleanProxy |
|---|---:|---:|---:|---:|
| `20260411_merlinmask_p128_b4_e20_s300_seed1337` | 17 | 0.001180 | 19.65 | 0.614 |

Improvement over the previous MERLIN release:

- previous release: `18.84` PSNR / `0.474` SSIM
- refreshed release: `19.65` PSNR / `0.614` SSIM

## Qualitative Assets

Release figure paths:

- `figures/20260411_merlinmask_p128_b4_e20_s300_seed1337/qual_grid.png`
- `figures/20260411_merlinmask_p128_b4_e20_s300_seed1337/qual_grid_residual.png`

Best screenshot assets for ship-visible comparison:

- `screenshots/hero/20260411_hero_ship_04_P0130_1800_2600_3600_4400.png`
- `screenshots/streamlit/20260411_streamlit_ship_focus_compare_all_id03_P0130_1800_2600_3600_4400.png`
- `screenshots/tensorboard/20260411_merlin_refresh_val_psnr.png`

## Notes And Interpretation

The block-noise refresh makes MERLIN visibly sharper on ship-focused demo crops and materially improves proxy metrics over the earlier MERLIN release. It still does not surpass the baseline or Noise2Noise proxy-clean numbers, which is expected in this setup because:

- the self-supervised target is still a corrupted view `A`, not cleanProxy
- blind-spot masking makes the task harder than direct proxy-supervised training
- the repo is intentionally CPU-first and lightweight rather than heavily tuned

Even so, the refreshed MERLIN result is much easier to defend in a public repo:

- the masking strategy is explicit and reproducible
- the visual behavior is less blurry than the previous release
- the code-generated screenshot and metric assets now tell the improvement story clearly
