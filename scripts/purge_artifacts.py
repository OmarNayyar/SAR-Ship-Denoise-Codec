from __future__ import annotations

#############################################################
# Bootstrap
#############################################################

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.run_naming import parse_run_id


#############################################################
# Discovery
#############################################################

METHODS = ("baseline", "n2n", "merlinmask")
ARTIFACT_ROOTS = (
    REPO_ROOT / "runs",
    REPO_ROOT / "checkpoints",
    REPO_ROOT / "figures",
    REPO_ROOT / "reports" / "artifacts",
)


def collect_latest_run_ids() -> dict[str, str]:
    scores: dict[str, int] = {}

    for root in ARTIFACT_ROOTS:
        if not root.exists():
            continue
        for child in root.iterdir():
            if not child.is_dir():
                continue
            if root.name == "checkpoints" and child.name == "best":
                continue
            if parse_run_id(child.name) is None:
                continue
            mtime = child.stat().st_mtime_ns
            scores[child.name] = max(scores.get(child.name, 0), mtime)

    latest: dict[str, tuple[int, str]] = {}
    for run_id, mtime in scores.items():
        parsed = parse_run_id(run_id)
        if parsed is None:
            continue
        method = parsed["method"]
        current = latest.get(method)
        if current is None or (mtime, run_id) > current:
            latest[method] = (mtime, run_id)

    return {method: latest[method][1] for method in METHODS if method in latest}


#############################################################
# Purge Planning
#############################################################

def build_delete_plan(latest_run_ids: dict[str, str]) -> list[Path]:
    keep_run_ids = set(latest_run_ids.values())
    delete_targets: list[Path] = []

    for root in ARTIFACT_ROOTS:
        if not root.exists():
            continue
        for child in root.iterdir():
            if root == REPO_ROOT / "checkpoints" and child.name == "best":
                continue
            if root == REPO_ROOT / "reports" / "artifacts" and child.name == ".gitkeep":
                continue

            if child.is_dir():
                if child.name in keep_run_ids:
                    continue
                delete_targets.append(child)
            else:
                if root == REPO_ROOT / "reports" / "artifacts" and child.name == ".gitkeep":
                    continue
                delete_targets.append(child)

    return sorted(delete_targets, key=lambda path: str(path))


#############################################################
# Deletion
#############################################################

def ensure_within_repo(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"Refusing to delete outside repo root: {resolved}")
    return resolved


def delete_path(path: Path) -> None:
    target = ensure_within_repo(path)
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()


#############################################################
# CLI
#############################################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Purge old run/checkpoint/figure/report artifacts.")
    parser.add_argument("--dry-run", action="store_true", help="Print deletions without removing anything.")
    return parser.parse_args()


#############################################################
# Entrypoint
#############################################################

def main() -> None:
    args = parse_args()
    latest_run_ids = collect_latest_run_ids()
    delete_plan = build_delete_plan(latest_run_ids)

    print("Keeping latest run ids:")
    for method in METHODS:
        print(f"  {method}: {latest_run_ids.get(method, '<none>')}")

    if not delete_plan:
        print("Nothing to delete.")
        return

    print("Delete targets:")
    for path in delete_plan:
        print(f"  {path.relative_to(REPO_ROOT)}")

    if args.dry_run:
        print(f"Dry run only. Would delete {len(delete_plan)} paths.")
        return

    for path in delete_plan:
        delete_path(path)

    print(f"Deleted {len(delete_plan)} paths.")


if __name__ == "__main__":
    main()
