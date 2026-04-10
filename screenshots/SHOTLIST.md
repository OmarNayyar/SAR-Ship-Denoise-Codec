# Screenshot Shot List

## Best Sample Ids To Try First

Use these fixed validation sample ids in the Streamlit app first:

- `855`
- `1704`
- `1140`
- `626`
- `632`
- `1257`

These were selected from the validation cache because they have strong visible structure and relatively large disagreement between `baseline`, `n2n`, and `merlinmask`.

Reference preview:

- `screenshots/20260410_candidate_compare_grid.png`

## Recommended Streamlit Screenshots

### 1. Best Side-by-Side Comparison

Filename:

- `screenshots/streamlit_compare_all_fixed855.png`

How:

1. Run `streamlit run apps/streamlit_app.py`
2. Enable `Compare all 3`
3. Set `Fixed sample id` to `855`
4. Keep corruption preset at `Default`
5. Capture the full view showing:
   - `cleanProxy`
   - `A_eval`
   - `mask`
   - `A_eval_masked`
   - `baseline_best`
   - `n2n_best`
   - `merlinmask_best`

Why:

- Good for the report because it shows the full denoising setup in one image.

### 2. Ship / Structure Focused Alternate

Filename:

- `screenshots/streamlit_compare_all_fixed1704.png`

How:

1. Keep `Compare all 3` enabled
2. Set `Fixed sample id` to `1704`
3. Capture the same layout

Why:

- Good backup option if sample `855` feels too noisy or not ship-like enough in the final screenshot.

### 3. MERLIN Difference Shot

Filename:

- `screenshots/streamlit_merlin_focus_fixed626.png`

How:

1. Disable `Compare all 3`
2. Select `merlinmask_best`
3. Set `Fixed sample id` to `626`
4. Keep `MERLIN mask mode = pixel`, `MERLIN mask p = 0.05`, `replace = mean`
5. Capture:
   - `cleanProxy`
   - `A_eval`
   - `mask`
   - `A_eval_masked`
   - `merlinmask_best`
   - `residual`

Why:

- Useful for explaining the self-supervised masked-input idea in the report.

### 4. LinkedIn Hero Image

Filename:

- `screenshots/linkedin_hero_compare_all_fixed855_crop.png`

How:

1. Start from `streamlit_compare_all_fixed855.png`
2. Crop tighter around:
   - `A_eval`
   - `baseline_best`
   - `n2n_best`
   - `merlinmask_best`
3. Leave `cleanProxy` visible if the crop still reads well

Why:

- Best for social media because the visual comparison is immediate.

## Recommended TensorBoard Screenshots

Note:

- The current scripted runs log scalars to TensorBoard, not image panels.
- TensorBoard is best for training-curve screenshots; Streamlit and `figures/` are best for human-visible denoising examples.

### 5. Validation Quality Curves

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

### 6. Validation SSIM Curves

Filename:

- `screenshots/tensorboard_val_ssim_comparison.png`

How:

1. Stay in `Scalars`
2. Search for `val_ssim`
3. Screenshot the overlaid comparison

Why:

- Good second chart if you want both PSNR and SSIM in the report.

### 7. Loss Curve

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
