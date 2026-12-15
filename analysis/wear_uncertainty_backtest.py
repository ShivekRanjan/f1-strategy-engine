r"""Is the engine's "one stop vs two" confidence honest? (METHODOLOGY §34)

For every dry race, the walk-forward engine's probability that its best
one-stop beats its best two-stop, with the wear rates treated as exact
(scale 0) and with their measured uncertainty sampled (scale 1, plus 0.5 / 2
on development only). Scored against whether most of the field one-stopped:
Brier score and log loss, lower is better.

Rule, fixed before results: wear uncertainty is switched on if, on 2024-25,
scale 1 beats scale 0 on both scores. 2026 is scored once.

    .venv\Scripts\python.exe analysis/wear_uncertainty_backtest.py 2024
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.data.race_rules import max_stint_laps  # noqa: E402
from f1se.engine import StrategyEngine  # noqa: E402
from f1se.models.wear_uncertainty import WEAR_SD  # noqa: E402
from f1se.sim.multicar_forecast import field_stops  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"


def main(year: int) -> None:
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    full = StrategyEngine.from_processed()
    scales = (0.0, 1.0) if year >= 2026 else (0.0, 0.5, 1.0, 2.0)
    rows = []
    for rnd in sorted(int(r) for r in dry[dry.year == year]["round"].unique()):
        race = dry[(dry.year == year) & (dry["round"] == rnd)]
        track = str(race["event_name"].iloc[0])
        stops = field_stops(race)[0]
        if track not in full.total_laps_by_track or stops < 1:
            continue
        eng = StrategyEngine.from_processed(as_of=(year, rnd))
        eng.total_laps_by_track[track] = full.total_laps_by_track[track]
        row = {"year": year, "round": rnd, "race": track, "field_stops": stops}
        for s in scales:
            eng.use_wear_uncertainty = s > 0
            eng.wear_sd = {k: v * s for k, v in WEAR_SD.items()}
            r = eng.one_stop_probability(track, season=year, max_stint_laps=max_stint_laps(year, track))
            row[f"p_{s:g}"] = None if r is None else r["p_one_stop"]
        rows.append(row)
        print(row, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(FIG / f"wear_uncertainty_{year}.csv", index=False)
    summarise(out)


def summarise(t: pd.DataFrame) -> None:
    cols = [c for c in t.columns if c.startswith("p_")]
    t = t.dropna(subset=cols)
    y = (t.field_stops == 1).astype(float)
    print(f"\n{len(t)} races, field one-stopped in {int(y.sum())}")
    print(f"  {'':<22}{'Brier':>7}{'log loss':>10}{'called right':>14}")
    base = np.full(len(t), y.mean())
    rows = [("always the base rate", base)] + [
        (f"uncertainty x{c[2:]}" if c != "p_0" else "wear rates as exact", t[c].to_numpy()) for c in cols]
    for name, p in rows:
        pc = np.clip(p, 0.02, 0.98)
        ll = -np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))
        print(f"  {name:<22}{np.mean((p - y) ** 2):7.3f}{ll:10.3f}{int(((p > 0.5) == (y == 1)).sum()):>10}/{len(t)}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summarise(pd.concat([pd.read_csv(FIG / f"wear_uncertainty_{y}.csv") for y in sys.argv[2:]]))
    else:
        main(int(sys.argv[1]))
