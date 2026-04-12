# SAR-Ship-Denoise-Codec

Public-data-only, CV-safe repo for comparing three denoising strategies on intensity-only HRSID JPG patches:

1. `baseline`: proxy-supervised synthetic corruption
2. `n2n`: Noise2Noise proxy training
3. `merlinmask`: MERLIN-inspired masked / blind-spot self-supervision

Everything is set up for deterministic, CPU-friendly runs and a recruiter-friendly Streamlit demo.

Final IEEE-style report:

- `research_paper/OmarNayyar_SAR_Denoising_IEEE_Report.pdf`

## Visual Preview

Ship-focused comparison panel from the public HRSID JPG set:

![Ship-centered denoiser comparison](screenshots/hero/20260411_hero_ship_04_P0130_1800_2600_3600_4400.png)

## Dataset Statement

This project uses **HRSID_JPG** intensity-only JPG imagery as a public proxy dataset. The original JPG patch is treated as a **cleanProxy** target for relative comparison only. There is **no clean SAR ground truth** in this setup, and the repo does **not** use pseudo-SLC, proprietary imagery, or private data links.

## Naming Convention

All scripted runs now use:

```text
YYYYMMDD_<method>_p<patch>_b<batch>_e<epochs>_s<steps>_seed<seed>
```

Examples from the current release:

- `20260410_baseline_p128_b4_e20_s300_seed1337`
- `20260410_n2n_p128_b4_e20_s300_seed1337`
- `20260411_merlinmask_p128_b4_e20_s300_seed1337`

## Methods

- **Baseline**: generate one synthetic corruption `A` from each cleanProxy patch and train `SmallUNet` with `A -> cleanProxy`.
- **Noise2Noise**: generate two independent corruptions `A` and `B` from the same cleanProxy patch and train `SmallUNet` with `A -> B`.
- **MERLIN-mask**: generate one corruption `A`, mask a subset of pixels or blocks, replace masked regions, and train `SmallUNet` with masked loss only on the masked positions.

Validation stays consistent across methods by using deterministic `A_eval` corruption and comparing predictions to cleanProxy.

## Install

```bash
pip install -r requirements.txt
```

## Train

Defaults are now:

- patch `128`
- batch `4`
- epochs `20`
- steps/epoch `300`
- seed `1337`
- device `cpu`

Exact commands:

```bash
python scripts/train_baseline.py --epochs 20
python scripts/train_noise2noise.py --epochs 20
python scripts/train_merlin_masked.py --epochs 20 --mask-mode block --replace noise --block-size 8 --num-blocks 8
```

The current MERLIN release defaults already use block masks plus noisy perturbation replacement.

## Purge Old Artifacts

Dry-run first:

```bash
python scripts/purge_artifacts.py --dry-run
```

Then apply:

```bash
python scripts/purge_artifacts.py
```

The purge script keeps only:

- the latest run per method that matches the naming convention
- `checkpoints/best/*`
- figures for the latest run ids
- report artifacts for the latest run ids

## TensorBoard

```bash
tensorboard --logdir runs
```

Each scripted run writes:

- `runs/<run_id>/`
- `checkpoints/<run_id>/epochXX.pt`
- `checkpoints/best/<method>_best.pt`
- `reports/artifacts/<run_id>/metrics.json`
- `reports/artifacts/<run_id>/best_epoch.json`
- `figures/<run_id>/qual_grid.png`
- `figures/<run_id>/qual_grid_residual.png`

## Streamlit Demo

```bash
streamlit run apps/streamlit_app.py
```

The app now:

- defaults to `checkpoints/best/baseline_best.pt`
- opens with `Compare all 3` enabled using `baseline_best`, `n2n_best`, and `merlinmask_best`
- defaults to the ship-focused raw crop mode when public HRSID annotations are available
- supports deterministic fixed validation-patch sampling via `Fixed sample id`
- supports `Ship-focused raw crop` mode using public HRSID annotations for clearer, more human-readable screenshots
- previews MERLIN with the mask config stored in the selected checkpoint
- keeps a lightweight raw-JPG crop mode when local public HRSID JPG files are present

Screenshot assets and capture notes live under `screenshots/`, with the current shot plan in `screenshots/SHOTLIST.md`.

To regenerate the ship-centered hero panels used in the screenshot pack:

```bash
python scripts/export_hero_shots.py --date-str 20260411
python scripts/export_metric_plots.py --date-str 20260411
```

## Results

Latest scripted release results pulled from `best_epoch.json`:

| Method | Run id | Best epoch | val PSNR vs cleanProxy | val SSIM vs cleanProxy | Best checkpoint |
|---|---|---:|---:|---:|---|
| baseline | `20260410_baseline_p128_b4_e20_s300_seed1337` | 13 | 23.66 | 0.834 | `checkpoints/best/baseline_best.pt` |
| n2n | `20260410_n2n_p128_b4_e20_s300_seed1337` | 17 | 23.66 | 0.834 | `checkpoints/best/n2n_best.pt` |
| merlinmask | `20260411_merlinmask_p128_b4_e20_s300_seed1337` | 17 | 19.65 | 0.614 | `checkpoints/best/merlinmask_best.pt` |

In this 128-patch, 20-epoch CPU run, the baseline and Noise2Noise models are effectively tied on proxy metrics. The refreshed MERLIN block-noise run still trails those two on proxy-clean PSNR, but it improves substantially over the earlier MERLIN release and produces visibly sharper ship-focused demo outputs.

## Model Zoo

Best checkpoints:

| Method | Checkpoint |
|---|---|
| baseline | `checkpoints/best/baseline_best.pt` |
| n2n | `checkpoints/best/n2n_best.pt` |
| merlinmask | `checkpoints/best/merlinmask_best.pt` |

Run-specific checkpoints:

| Run id | Checkpoint directory |
|---|---|
| `20260410_baseline_p128_b4_e20_s300_seed1337` | `checkpoints/20260410_baseline_p128_b4_e20_s300_seed1337/` |
| `20260410_n2n_p128_b4_e20_s300_seed1337` | `checkpoints/20260410_n2n_p128_b4_e20_s300_seed1337/` |
| `20260411_merlinmask_p128_b4_e20_s300_seed1337` | `checkpoints/20260411_merlinmask_p128_b4_e20_s300_seed1337/` |

## Repo Layout

- `apps/streamlit_app.py`: interactive comparison app
- `scripts/train_baseline.py`: baseline training
- `scripts/train_noise2noise.py`: Noise2Noise training
- `scripts/train_merlin_masked.py`: MERLIN-style masked training
- `scripts/purge_artifacts.py`: cleanup tool for old experiment artifacts
- `src/config/experiment_config.py`: dataclass configs
- `src/utils/run_naming.py`: run-id helper
- `src/train/trainer.py`: shared training, validation, best-checkpoint, and figure helpers
- `src/infer/`: checkpoint loading and inference utilities

## Limitations

- **Proxy-clean caveat**: PSNR and SSIM are reported against the original intensity JPG patch, not against true clean SAR ground truth.
- **Intensity-only caveat**: this repo operates on intensity-only JPG imagery, so it is not a substitute for fully supervised despeckling on calibrated SAR complex data.
- **CPU-first defaults**: the scripts are intentionally small and reproducible; they are for comparison and demo value rather than production-grade SAR restoration.
