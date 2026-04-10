# Day 3 Results: MERLIN-inspired Masked Self-Supervision

## Setup

- Dataset: HRSID_JPG intensity-only JPG patches
- Patch: 128
- Batch: 4
- Epochs: 2
- Steps/epoch: 300
- Seed: 1337
- Device: CPU-only
- Validation target: cleanProxy patch

## Method

The MERLIN-style training path uses masked self-supervision on synthetic corruption `A`:

- sample a cleanProxy patch
- generate one corruption `A`
- sample a deterministic mask `M`
- build `A_masked` by replacing masked pixels
- predict `pred = f(A_masked)`
- compute masked loss only on locations where `M == 1`

Evaluation is kept comparable to the baseline and Noise2Noise scripts:

- build deterministic `A_eval`
- build deterministic `A_eval_masked`
- run `pred(A_eval_masked)`
- report PSNR / SSIM against cleanProxy

## Key Metrics

The current GitHub-ready release run for the MERLIN-style method is:

- `20260410_merlinmask_p128_b4_e20_s300_seed1337`

Best epoch for that release run:

| Run id | Best epoch | val_loss | val PSNR vs cleanProxy | val SSIM vs cleanProxy |
|---|---:|---:|---:|---:|
| `20260410_merlinmask_p128_b4_e20_s300_seed1337` | 17 | 0.002368 | 18.84 | 0.474 |

## Qualitative Grid

Release figure paths:

- `figures/20260410_merlinmask_p128_b4_e20_s300_seed1337/qual_grid.png`
- `figures/20260410_merlinmask_p128_b4_e20_s300_seed1337/qual_grid_residual.png`

## Notes And Interpretation

MERLIN-masked underperforms Noise2Noise in this proxy-clean setting for a few practical reasons:

- the target during training is still a synthetically corrupted view `A`, so the model is not directly optimized toward cleanProxy
- masking prevents trivial identity mapping, but it also makes the learning problem harder with only two short CPU epochs
- the proxy task is intensity-only JPG restoration rather than true SAR blind-spot despeckling on clean/noisy pairs

Even so, the run is still useful because it demonstrates the self-supervision mechanics clearly:

- deterministic masked-input construction
- masked-only loss
- blind-spot style evaluation path
- reproducible artifacts and figures that can be discussed in a CV or interview
