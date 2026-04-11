from __future__ import annotations

#############################################################
# Bootstrap
#############################################################

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


#############################################################
# Imports
#############################################################

import argparse
import json
from datetime import date

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.utils.io import ensure_dir
from src.utils.run_naming import parse_run_id


#############################################################
# Run Discovery
#############################################################

METHODS = ("baseline", "n2n", "merlinmask")
MERLIN_REFERENCE_METRICS = REPO_ROOT / "reports" / "reference" / "20260410_merlinmask_previous_release_metrics.json"


def run_scores() -> dict[str, int]:
    scores: dict[str, int] = {}
    for root_name in ("runs", "reports/artifacts"):
        root = REPO_ROOT / root_name
        if not root.exists():
            continue
        for child in root.iterdir():
            if not child.is_dir():
                continue
            parsed = parse_run_id(child.name)
            if parsed is None:
                continue
            scores[child.name] = max(scores.get(child.name, 0), child.stat().st_mtime_ns)
    return scores


def latest_runs_by_method() -> dict[str, str]:
    scores = run_scores()
    latest: dict[str, tuple[int, str]] = {}
    for run_id, score in scores.items():
        parsed = parse_run_id(run_id)
        if parsed is None:
            continue
        method = parsed["method"]
        current = latest.get(method)
        if current is None or (score, run_id) > current:
            latest[method] = (score, run_id)
    return {method: item[1] for method, item in latest.items()}


def recent_runs_for_method(method: str, limit: int = 2) -> list[str]:
    scores = run_scores()
    candidates = []
    for run_id, score in scores.items():
        parsed = parse_run_id(run_id)
        if parsed is None or parsed["method"] != method:
            continue
        candidates.append((score, run_id))
    candidates.sort(reverse=True)
    return [run_id for _, run_id in candidates[:limit]]


def comparable_runs_for_method(method: str, reference_run_id: str, limit: int = 2) -> list[str]:
    reference = parse_run_id(reference_run_id)
    if reference is None:
        return []
    scores = run_scores()
    candidates = []
    for run_id, score in scores.items():
        parsed = parse_run_id(run_id)
        if parsed is None or parsed["method"] != method:
            continue
        if parsed["epochs"] != reference["epochs"] or parsed["steps"] != reference["steps"]:
            continue
        candidates.append((score, run_id))
    candidates.sort(reverse=True)
    return [run_id for _, run_id in candidates[:limit]]


#############################################################
# Scalar Loading
#############################################################

def load_scalars_from_events(run_id: str, tag: str) -> tuple[list[int], list[float]]:
    runs_dir = REPO_ROOT / "runs" / run_id
    if not runs_dir.exists():
        return [], []
    accumulator = EventAccumulator(str(runs_dir))
    accumulator.Reload()
    if tag not in accumulator.Tags().get("scalars", []):
        return [], []
    events = accumulator.Scalars(tag)
    return [int(event.step) for event in events], [float(event.value) for event in events]


def load_scalars_from_metrics_file(metrics_path: Path, tag: str) -> tuple[list[int], list[float]]:
    if not metrics_path.exists():
        return [], []
    payload = json.loads(metrics_path.read_text())
    history = payload.get("history", [])
    steps = [int(record["epoch"]) for record in history if tag in record]
    values = [float(record[tag]) for record in history if tag in record]
    return steps, values


def load_scalars_from_metrics(run_id: str, tag: str) -> tuple[list[int], list[float]]:
    metrics_path = REPO_ROOT / "reports" / "artifacts" / run_id / "metrics.json"
    return load_scalars_from_metrics_file(metrics_path, tag)


def load_scalars(run_id: str, tag: str) -> tuple[list[int], list[float]]:
    steps, values = load_scalars_from_metrics(run_id, tag)
    if steps:
        return steps, values
    return load_scalars_from_events(run_id, tag)


#############################################################
# Plotting
#############################################################

def plot_metric(
    out_path: Path,
    title: str,
    ylabel: str,
    tag: str,
    run_map: dict[str, str],
) -> None:
    colors = {
        "baseline": "#1f77b4",
        "n2n": "#2ca02c",
        "merlinmask": "#d62728",
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for method, run_id in run_map.items():
        steps, values = load_scalars(run_id, tag)
        if not steps:
            continue
        ax.plot(
            steps,
            values,
            label=f"{method} ({run_id})",
            linewidth=2.2,
            marker="o",
            markersize=4.5,
            color=colors.get(method),
        )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_merlin_refresh(out_path: Path, tag: str, ylabel: str) -> None:
    latest = latest_runs_by_method().get("merlinmask")
    if latest is None:
        return
    run_ids = comparable_runs_for_method("merlinmask", latest, limit=2)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    plotted = False

    if MERLIN_REFERENCE_METRICS.exists():
        steps, values = load_scalars_from_metrics_file(MERLIN_REFERENCE_METRICS, tag)
        if steps:
            payload = json.loads(MERLIN_REFERENCE_METRICS.read_text())
            run_name = payload.get("run_name", "previous release merlinmask")
            ax.plot(
                steps,
                values,
                label=f"previous release merlinmask ({run_name})",
                linewidth=2.2,
                marker="o",
                markersize=4.5,
                color="#7f7f7f",
            )
            plotted = True

    elif len(run_ids) >= 2:
        previous_run_id = reversed(run_ids)
        for color, label, run_id in zip(("#7f7f7f",), ("previous release merlinmask",), previous_run_id):
            steps, values = load_scalars(run_id, tag)
            if not steps:
                continue
            ax.plot(
                steps,
                values,
                label=f"{label} ({run_id})",
                linewidth=2.2,
                marker="o",
                markersize=4.5,
                color=color,
            )
            plotted = True

    steps, values = load_scalars(latest, tag)
    if steps:
        ax.plot(
            steps,
            values,
            label=f"current release merlinmask ({latest})",
            linewidth=2.2,
            marker="o",
            markersize=4.5,
            color="#d62728",
        )
        plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax.set_title(f"MERLIN refresh comparison: {ylabel}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


#############################################################
# Main
#############################################################

def main() -> None:
    parser = argparse.ArgumentParser(description="Export publication-ready metric plots from logged experiment histories.")
    parser.add_argument("--date-str", type=str, default="", help="Override output date prefix as YYYYMMDD.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "screenshots" / "tensorboard",
        help="Directory for exported plot PNGs.",
    )
    args = parser.parse_args()

    out_dir = ensure_dir(args.out_dir)
    run_date = args.date_str or date.today().strftime("%Y%m%d")
    latest = latest_runs_by_method()
    run_map = {method: latest[method] for method in METHODS if method in latest}
    if not run_map:
        raise FileNotFoundError("No run directories found for metric plot export.")

    plot_metric(
        out_path=out_dir / f"{run_date}_release_val_psnr.png",
        title="Validation PSNR vs cleanProxy",
        ylabel="PSNR (dB)",
        tag="val_psnr",
        run_map=run_map,
    )
    plot_metric(
        out_path=out_dir / f"{run_date}_release_val_ssim.png",
        title="Validation SSIM vs cleanProxy",
        ylabel="SSIM",
        tag="val_ssim",
        run_map=run_map,
    )
    plot_metric(
        out_path=out_dir / f"{run_date}_release_val_loss.png",
        title="Validation loss",
        ylabel="MSE loss",
        tag="val_loss",
        run_map=run_map,
    )
    plot_merlin_refresh(
        out_path=out_dir / f"{run_date}_merlin_refresh_val_psnr.png",
        tag="val_psnr",
        ylabel="PSNR (dB)",
    )
    plot_merlin_refresh(
        out_path=out_dir / f"{run_date}_merlin_refresh_val_ssim.png",
        tag="val_ssim",
        ylabel="SSIM",
    )
    print(f"Saved metric plots to {out_dir.relative_to(REPO_ROOT).as_posix()}")


#############################################################
# Entrypoint
#############################################################

if __name__ == "__main__":
    main()
