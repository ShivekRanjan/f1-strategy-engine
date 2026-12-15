r"""Walk-forward test of the pre-race multi-car stop-count forecast (METHODOLOGY §29).

For each race, everything is built from what was known before it: the
engine (as_of), the qualifying grid, predicted pace (fitted on earlier races),
neutralisations sampled from the engine's per-track model, and rivals mixing
one- and two-stops as the field did at this circuit last time. Scored against
the stop count most of the field actually ran, next to the free-air engine
and the plain baselines.

Developed on 2024-25 (each with earlier seasons as history); 2026 is the test.

    .venv\Scripts\python.exe analysis/multicar_forecast_backtest.py 2024 2025
    .venv\Scripts\python.exe analysis/multicar_forecast_backtest.py 2026
"""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.data.race_rules import max_stint_laps  # noqa: E402
from f1se.engine import StrategyEngine  # noqa: E402
from f1se.sim.multicar import TrafficParams  # noqa: E402
from f1se.sim.multicar_forecast import field_stops, forecast_race  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"


def main(years: list[int]) -> None:
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    res = pd.read_parquet(PROC / "results.parquet")
    pace_hist = pd.read_csv(FIG / "race_pace_offsets.csv")
    params = TrafficParams(**json.loads((FIG / "multicar_params.json").read_text()))
    full = StrategyEngine.from_processed()
    rows = []
    for year in years:
        for rnd in sorted(int(r) for r in dry[dry.year == year]["round"].unique()):
            race = dry[(dry.year == year) & (dry["round"] == rnd)]
            track = str(race["event_name"].iloc[0])
            if track not in full.total_laps_by_track:
                continue
            before = (dry.year < year) | ((dry.year == year) & (dry["round"] < rnd))
            past = dry[before]
            eng = StrategyEngine.from_processed(as_of=(year, rnd))
            eng.total_laps_by_track[track] = full.total_laps_by_track[track]
            cap = max_stint_laps(year, track)

            # what was known before the race
            field = res[(res.year == year) & (res["round"] == rnd)][["driver", "team", "grid"]]
            hist = pace_hist[(pace_hist.year < year) | ((pace_hist.year == year) & (pace_hist["round"] < rnd))]
            fc = forecast_race(eng, year, track, field, past, hist, params, cap=cap, seed=rnd)
            free_air = len(eng.recommend(track, season=year, n_runs=1500, max_stint_laps=cap,
                                         max_stops=3 if cap else 2)["best"]["pit_laps"])
            actual, _ = field_stops(race)
            # "The field here last time". A recorded 0 means last year's race
            # here was wet (no dry stints to count): that is no information, so
            # fall back to one stop as when there is no previous edition. Until
            # §30 the 0 was kept as the call, a guaranteed miss in a dry race.
            last_here = fc["last_here"] or 1
            share = fc["rival_share_2stop"]
            rows.append({"year": year, "round": rnd, "race": track, "field": actual, "forecast": fc["call"],
                         "gain_one_stop": fc["gain_one_stop"], "free_air": free_air,
                         "always_one": 1, "last_here": last_here, "rival_share_2stop": round(share, 2)})
            print(rows[-1], flush=True)

    t = pd.DataFrame(rows)
    tag = "-".join(map(str, years))
    t.to_csv(FIG / f"multicar_forecast_{tag}.csv", index=False)
    print(f"\n{tag}: matches with the field's stop count ({len(t)} races)")
    for c in ("forecast", "free_air", "always_one", "last_here"):
        print(f"  {c:<12} {int((t[c] == t['field']).sum())}/{len(t)}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2024, 2025])
