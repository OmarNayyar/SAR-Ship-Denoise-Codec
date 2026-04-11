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
  - `screenshots/hero/20260411_hero_ship_01_P0130_2400_3200_4800_5600.png`
  - `screenshots/hero/20260411_hero_ship_02_P0130_3600_4400_6600_7400.png`
  - `screenshots/hero/20260411_hero_ship_03_P0130_4200_5000_7200_8000.png`
  - `screenshots/hero/20260411_hero_ship_04_P0130_1800_2600_3600_4400.png`
- The best compare-all panels that mirror the app layout are:
  - `screenshots/streamlit/20260411_streamlit_ship_focus_compare_all_id00_P0130_2400_3200_4800_5600.png`
  - `screenshots/streamlit/20260411_streamlit_ship_focus_compare_all_id03_P0130_1800_2600_3600_4400.png`
- The best labeled metric plots are:
  - `screenshots/tensorboard/20260411_release_val_psnr.png`
  - `screenshots/tensorboard/20260411_release_val_ssim.png`
  - `screenshots/tensorboard/20260411_merlin_refresh_val_psnr.png`
- The refreshed release grids are also available:
  - `screenshots/figures/01_baseline_qual_grid.png`
  - `screenshots/figures/02_n2n_qual_grid.png`
  - `screenshots/figures/03_merlinmask_qual_grid.png`

## Reproducible Asset Pipeline

Everything important in this folder can now be regenerated through code:

```bash
python scripts/export_hero_shots.py --date-str 20260411
python scripts/export_metric_plots.py --date-str 20260411
```

The app also opens on the ship-focused crop mode by default, so if you want an actual Streamlit UI screenshot later, use:

1. `streamlit run apps/streamlit_app.py`
2. keep `Compare all 3` on
3. keep `Sample source = Ship-focused raw crop`
4. try `Fixed sample id = 0`, `1`, `2`, or `3`

## Recommended Source Of Truth

Use `screenshots/SHOTLIST.md` for the current sample ids, filenames, and capture instructions.
