r"""Measure every car's race pace, for the pre-race forecaster's history (METHODOLOGY §29).

Each driver's pace offset relative to the field median, from free-air laps
(more than 2 s to the car ahead), with tyre age, compound and fuel taken out
(the same measurement as the replay, multicar_replay.py). The forecaster
predicts the next race's pace from these.

Rewrites analysis/figures/race_pace_offsets.csv from the lap data on disk.
scripts/refresh_laps.ps1 runs it after each lap pull, so the pre-registration
bot always forecasts from every race run so far.

    .venv\Scripts\python.exe analysis/race_pace_offsets.py
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.eda import estimate_pit_loss  # noqa: E402

sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
from multicar_replay import PROC, race_inputs  # noqa: E402

OUT = PROJECT_ROOT / "analysis" / "figures" / "race_pace_offsets.csv"


def main() -> int:
    rl, dry, res = (pd.read_parquet(PROC / f"{f}.parquet") for f in ("race_laps", "dry_laps", "results"))
    pit = estimate_pit_loss(rl)
    rows = []
    for y, r in sorted(rl[["year", "round"]].drop_duplicates().itertuples(index=False)):
        inp = race_inputs(int(y), int(r), rl, dry, res, pit, {})
        if not inp:
            continue
        med = pd.Series({c["driver"]: c["pace_offset"] for c in inp["cars"]}).median()
        team = res[(res.year == y) & (res["round"] == r)].set_index("driver").team
        rows.extend({"year": int(y), "round": int(r), "race": inp["track"], "driver": c["driver"],
                     "team": team.get(c["driver"]), "grid": c["grid"], "rel_pace": c["pace_offset"] - med}
                    for c in inp["cars"])
    t = pd.DataFrame(rows)
    old = len(pd.read_csv(OUT)) if OUT.exists() else 0
    if len(t) < old:   # every builder refuses to shrink a dataset
        print(f"refusing to shrink {OUT.name}: {old} -> {len(t)} rows")
        return 1
    t.to_csv(OUT, index=False)
    print(f"{OUT.name}: {len(t)} driver-races over {t.groupby(['year', 'round']).ngroups} races "
          f"(last {int(t.year.max())} round {int(t[t.year == t.year.max()]['round'].max())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
