r"""How wrong is the engine's wear rate before a race? (METHODOLOGY §34)

For every race, the walk-forward engine's predicted wear rate per compound
(built only from earlier races) against the race's measured median stint
slope, the same target as backtest_2026_season.py. The errors are what the
simulator's parameter uncertainty is fitted from (`wear_uncertainty.py`).

    .venv\Scripts\python.exe analysis/wear_errors.py 2024
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.eda import fit_stint_slopes  # noqa: E402
from f1se.engine import StrategyEngine  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"
COMPS = ("SOFT", "MEDIUM", "HARD")
MIN_STINTS = 3   # a compound needs this many stints in the race to be measured


def main(year: int) -> None:
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    rows = []
    for rnd in sorted(int(r) for r in dry[dry.year == year]["round"].unique()):
        race = dry[(dry.year == year) & (dry["round"] == rnd)]
        track = str(race["event_name"].iloc[0])
        sl = fit_stint_slopes(race.dropna(subset=["tyre_life", "lap_time_fuel_corr_s"]).assign(race=track))
        if sl.empty:
            continue
        sl["compound"] = sl["compound"].astype(str)
        eng = StrategyEngine.from_processed(as_of=(year, rnd))
        model = eng._model_for(year)
        for c, g in sl.groupby("compound"):
            if c not in COMPS or len(g) < MIN_STINTS:
                continue
            rows.append({"year": year, "round": rnd, "race": track, "compound": c, "n_stints": len(g),
                         "predicted": float(model.slope(c, track)),
                         "actual": float(g["slope_s_per_lap"].median())})
        print(rows[-1] if rows else track, flush=True)
    t = pd.DataFrame(rows)
    t["error"] = t["actual"] - t["predicted"]
    t.to_csv(FIG / f"wear_errors_{year}.csv", index=False)
    print(t.groupby("compound")["error"].agg(["mean", "std", "size"]).round(4))


if __name__ == "__main__":
    main(int(sys.argv[1]))
