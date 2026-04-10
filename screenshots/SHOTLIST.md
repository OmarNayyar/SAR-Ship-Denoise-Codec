# Screenshot Shot List

## Best Ship-Focused Sample Ids To Try First

Use these in the Streamlit app with:

- `Compare all 3 = on`
- `Sample source = Ship-focused raw crop`

- `0`
- `1`
- `2`
- `3`

These ids come from the new annotation-guided ship crop mode, so they are much more readable to a casual viewer than the older validation-cache patches.

Reference preview:

- `screenshots/hero/20260410_ship_hero_compare_candidates.png`
- `screenshots/hero/20260410_raw_ship_candidates.png`

## Best Exported Hero Panels Already On Disk

These are the strongest repo-ready visuals right now:

- `screenshots/hero/20260410_hero_ship_01_P0130_2400_3200_4800_5600.png`
- `screenshots/hero/20260410_hero_ship_02_P0130_3600_4400_6600_7400.png`
- `screenshots/hero/20260410_hero_ship_03_P0130_4200_5000_7200_8000.png`
- `screenshots/hero/20260410_hero_ship_04_P0130_1800_2600_3600_4400.png`

The clearest single panel for GitHub and LinkedIn is usually:

- `screenshots/hero/20260410_hero_ship_04_P0130_1800_2600_3600_4400.png`

## Recommended Streamlit Screenshots

### 1. Best Ship-Focused Compare-All Shot

Filename:

- `screenshots/streamlit/streamlit_ship_focus_compare_all_id0.png`

How:

1. Run `streamlit run apps/streamlit_app.py`
2. Enable `Compare all 3`
3. Set `Sample source = Ship-focused raw crop`
4. Set `Fixed sample id = 0`
5. Keep corruption preset at `Default`
6. Capture the full view showing:
   - `cleanProxy`
   - `A_eval`
   - `mask`
   - `A_eval_masked`
   - `baseline_best`
   - `n2n_best`
   - `merlinmask_best`

Why:

- Best app-native hero shot right now because the ship silhouette is visible without needing much explanation.

### 2. Alternate Ship-Focused Compare-All Shot

Filename:

- `screenshots/streamlit/streamlit_ship_focus_compare_all_id1.png`

How:

1. Keep `Compare all 3` enabled
2. Keep `Sample source = Ship-focused raw crop`
3. Set `Fixed sample id = 1`
4. Capture the same layout

Why:

- Good backup if sample `0` feels too busy.

### 3. Legacy Validation-Patch Compare Shot

Filename:

- `screenshots/streamlit/streamlit_compare_all_fixed855.png`

Why:

- Still useful if you want the cleanest visual disagreement between methods, even though it is less obviously ship-like.

### 4. MERLIN Difference Shot

Filename:

- `screenshots/streamlit/streamlit_merlin_focus_fixed626.png`

Why:

- Useful for explaining the self-supervised masked-input idea in the report.

### 5. LinkedIn Hero Image

Filename:

- `screenshots/linkedin_hero_ship_focus_id0_crop.png`

How:

1. Start from `streamlit_ship_focus_compare_all_id0.png` or `screenshots/hero/20260410_hero_ship_04_P0130_1800_2600_3600_4400.png`
2. Crop tighter around:
   - `A_eval`
   - `baseline_best`
   - `n2n_best`
   - `merlinmask_best`
3. Leave the original ship crop visible if the crop still reads well

Why:

- Best for social media because the visual comparison is immediate.

## Recommended TensorBoard Screenshots

Note:

- The current scripted runs log scalars to TensorBoard, not image panels.
- TensorBoard is best for training-curve screenshots; Streamlit and `figures/` are best for human-visible denoising examples.

### 6. Validation Quality Curves

Filename:

- `screenshots/tensorboard_val_psnr_comparison.png`

How:

1. Run `tensorboard --logdir runs`
2. Open the `Scalars` tab
3. Search for `val_psnr`
4. Pin the three runs:
   - `20260410_baseline_p128_b4_e20_s300_seed1337`
   - `20260410_n2n_p128_b4_e20_s300_seed1337`
   - `20260410_merlinmask_p128_b4_e20_s300_seed1337`
5. Screenshot the overlaid `val_psnr` chart

Why:

- Best single TensorBoard image for the report.

### 7. Validation SSIM Curves

Filename:

- `screenshots/tensorboard_val_ssim_comparison.png`

How:

1. Stay in `Scalars`
2. Search for `val_ssim`
3. Screenshot the overlaid comparison

Why:

- Good second chart if you want both PSNR and SSIM in the report.

### 8. Loss Curve

Filename:

- `screenshots/tensorboard_train_vs_val_loss_baseline.png`

How:

1. Filter to the baseline run
2. Capture `train_loss` and `val_loss`

Why:

- Good for a methods / training subsection, but less useful than PSNR for LinkedIn.

## Extra Saved Figures Already On Disk

If you want non-UI images for the report, these are already good:

- `figures/20260410_baseline_p128_b4_e20_s300_seed1337/qual_grid.png`
- `figures/20260410_n2n_p128_b4_e20_s300_seed1337/qual_grid.png`
- `figures/20260410_merlinmask_p128_b4_e20_s300_seed1337/qual_grid.png`

Good filenames if you copy them into `screenshots/`:

- `screenshots/baseline_qual_grid_release.png`
- `screenshots/n2n_qual_grid_release.png`
- `screenshots/merlinmask_qual_grid_release.png`
