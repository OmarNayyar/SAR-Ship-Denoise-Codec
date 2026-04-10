# Screenshots

This folder stores GitHub-ready report and LinkedIn visuals.

## Current Layout

- `screenshots/streamlit/`
- `screenshots/tensorboard/`
- `screenshots/figures/`
- `screenshots/SHOTLIST.md`

## What Looks Good Right Now

- The TensorBoard screenshots are good and already presentation-ready:
  - `screenshots/tensorboard/tensorboard_val_psnr_comparison.png`
  - `screenshots/tensorboard/tensorboard_val_ssim_comparison.png`
- The Streamlit screenshots are clean and consistent:
  - `screenshots/streamlit/streamlit_compare_all_fixed855.png`
  - `screenshots/streamlit/streamlit_compare_all_fixed1704.png`
  - `screenshots/streamlit/streamlit_merlin_focus_fixed626.png`

## One Honest Visual Caveat

The current fixed validation samples are strong for showing model differences, but they are mostly **texture-heavy clutter patches**, not clearly recognizable ships to a casual viewer.

That means:

- they are fine for the repo and technical report
- they are not the strongest possible hero images for a LinkedIn post

If you want more human-obvious visuals later, the best next pass is:

1. use the Streamlit raw-JPG mode
2. hunt for a crop where the ship silhouette is clearer
3. keep `Compare all 3` enabled on that same crop

## Recommended Source Of Truth

Use `screenshots/SHOTLIST.md` for the current sample ids, filenames, and capture instructions.
