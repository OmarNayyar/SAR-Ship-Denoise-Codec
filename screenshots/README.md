# Screenshots

This folder stores GitHub-ready report and LinkedIn visuals.

## Current Layout

- `screenshots/hero/`
- `screenshots/streamlit/`
- `screenshots/tensorboard/`
- `screenshots/figures/`
- `screenshots/SHOTLIST.md`

## Strongest Assets Right Now

- The best human-readable visuals are the ship-centered comparison panels:
  - `screenshots/hero/20260410_hero_ship_01_P0130_2400_3200_4800_5600.png`
  - `screenshots/hero/20260410_hero_ship_02_P0130_3600_4400_6600_7400.png`
  - `screenshots/hero/20260410_hero_ship_03_P0130_4200_5000_7200_8000.png`
  - `screenshots/hero/20260410_hero_ship_04_P0130_1800_2600_3600_4400.png`
- The TensorBoard screenshots are good and already presentation-ready:
  - `screenshots/tensorboard/tensorboard_val_psnr_comparison.png`
  - `screenshots/tensorboard/tensorboard_val_ssim_comparison.png`
- The existing Streamlit screenshots are still clean and consistent:
  - `screenshots/streamlit/streamlit_compare_all_fixed855.png`
  - `screenshots/streamlit/streamlit_compare_all_fixed1704.png`
  - `screenshots/streamlit/streamlit_merlin_focus_fixed626.png`

## Best New Streamlit Capture Path

For better app screenshots than the older validation-patch examples:

1. run `streamlit run apps/streamlit_app.py`
2. enable `Compare all 3`
3. set `Sample source = Ship-focused raw crop`
4. try `Fixed sample id = 0`, `1`, `2`, or `3`
5. capture the full comparison row for the sample you like best

The app now uses public HRSID annotations to center those crops on large ship instances.

To regenerate the ship-centered comparison panels already saved in `screenshots/hero/`:

```bash
python scripts/export_hero_shots.py
```

## Recommended Source Of Truth

Use `screenshots/SHOTLIST.md` for the current sample ids, filenames, and capture instructions.
