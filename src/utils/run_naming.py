from __future__ import annotations

#############################################################
# Imports
#############################################################

from datetime import datetime
import re


#############################################################
# Run Id Regex
#############################################################

RUN_ID_RE = re.compile(
    r"^(?P<date>\d{8})_(?P<method>baseline|n2n|merlinmask)_p(?P<patch>\d+)_b(?P<batch>\d+)_e(?P<epochs>\d+)_s(?P<steps>\d+)_seed(?P<seed>\d+)$"
)


#############################################################
# Public Helpers
#############################################################

def make_run_id(
    method: str,
    patch: int,
    batch: int,
    epochs: int,
    steps_per_epoch: int,
    seed: int,
    date_str: str | None = None,
) -> str:
    run_date = date_str or datetime.now().strftime("%Y%m%d")
    return (
        f"{run_date}_{method}_p{int(patch)}_b{int(batch)}_e{int(epochs)}"
        f"_s{int(steps_per_epoch)}_seed{int(seed)}"
    )


def parse_run_id(run_id: str) -> dict[str, str] | None:
    match = RUN_ID_RE.match(run_id)
    if match is None:
        return None
    return match.groupdict()
