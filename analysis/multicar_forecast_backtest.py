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
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.data.race_rules import max_stint_laps  # noqa: E402
from f1se.engine import StrategyEngine  # noqa: E402
from f1se.models.compound_pace import pooled_offsets, season_offsets  # noqa: E402
from f1se.sim.multicar import TrafficParams  # noqa: E402
from f1se.sim.multicar_forecast import forecast_stop_call, predict_pace  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"
FUEL = 0.03 * 110.0


def field_stops(race: pd.DataFrame) -> tuple[int, float]:
    stops = race.groupby("driver", observed=True)["stint"].nunique() - 1
    return int(Counter(stops).most_common(1)[0][0]), float((stops >= 2).mean())


def plans_for(eng, track, year, cap):
    plans = {}
    for k in (1, 2):
        try:
            rec = eng.recommend(track, season=year, n_runs=1500, max_stops=k, top_k=64, max_stint_laps=cap)
        except ValueError:
            continue
        c = [p for p in rec["shortlist"] if p["n_stops"] == k]
        if c:
            plans[k] = (list(c[0]["compounds"]), list(c[0]["pit_laps"]))
    return plans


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
            total = full.total_laps_by_track[track]
            eng.total_laps_by_track[track] = total
            cap = max_stint_laps(year, track)

            # what was known before the race
            field = res[(res.year == year) & (res["round"] == rnd)][["driver", "team", "grid"]].copy()
            field["grid"] = field["grid"].fillna(0).astype(int).replace(0, 22)
            hist = pace_hist[(pace_hist.year < year) | ((pace_hist.year == year) & (pace_hist["round"] < rnd))]
            pace = predict_pace(hist, field)
            plans = plans_for(eng, track, year, cap)
            model = eng._model_for(year)
            era = past[past.year >= 2026] if year >= 2026 else past[past.year < 2026]
            offsets = pooled_offsets(season_offsets(era if era["round"].nunique() >= 3 else past))

            def lap_time(comp, age, lap, _m=model, _t=track, _o=offsets, _n=total):
                return _o.get(comp, 0.0) + _m.slope(comp, _t) * age + FUEL * max(_n - lap, 0) / _n

            prev_here = past[past.event_name == track]
            if len(prev_here):
                last = prev_here[prev_here.year == prev_here.year.max()]
                last = last[last["round"] == last["round"].max()]
                share = field_stops(last)[1]
            else:
                share = float(np.mean([field_stops(g)[1] for _, g in past[past.year == past.year.max()].groupby("round")]))

            fc = forecast_stop_call(dict(zip(field.driver, field.grid)), pace, plans, total, lap_time,
                                    pit_loss=eng._pit_loss(track), sc_model=eng._sc_model(track, season=year),
                                    difficulty=eng.overtaking.difficulty.get(track, eng.overtaking.default_difficulty),
                                    rival_two_stop_share=share, params=params, runs=16, seed=rnd)
            free_air = len(eng.recommend(track, season=year, n_runs=1500, max_stint_laps=cap,
                                         max_stops=3 if cap else 2)["best"]["pit_laps"])
            actual, _ = field_stops(race)
            last_here = field_stops(last)[0] if len(prev_here) else 1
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
