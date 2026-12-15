r"""Fixing the late pit lap (METHODOLOGY §32): three ways to time the stops.

§31: the single-car engine first stops ~7 laps after the field and loses to
the circuit's own history. For the stop count the multi-car forecaster calls,
three plans are compared, walk-forward:

  * engine: the engine's best plan for that stop count (what the bot locks now);
  * history shift: the same plan moved so the first stop falls when the field
    usually first stops at this circuit (later stops keep their spacing);
  * multi-car: the plan from the engine's shortlist that finishes highest in the
    multi-car simulator, rivals stopping when the field usually does here;
  * anchored: the engine's plan, from its ranked shortlist, whose first stop is
    nearest the field's usual first stop here (added after the first dev run,
    before 2026 was looked at: a moved plan keeps its tyres, so moving a
    hard-then-soft plan from lap 41 to lap 15 leaves a soft for 40 laps).

Rule, fixed before any result was seen: the method with the lowest first-stop
error on 2024-25 dry races, among plans that obey the engine's tyre-life
limits, is adopted and scored once on 2026. The multi-car choice is slow and
already measured on 2024-25, so it runs only with --multicar.

    .venv\Scripts\python.exe analysis/pit_lap_fix_backtest.py 2024
    .venv\Scripts\python.exe analysis/pit_lap_fix_backtest.py 2025
    .venv\Scripts\python.exe analysis/pit_lap_fix_backtest.py 2026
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
from f1se.models.pit_timing import first_stop_table, history_first_stop  # noqa: E402
from f1se.sim.multicar import TrafficParams  # noqa: E402
from f1se.sim.multicar_forecast import (  # noqa: E402
    anchored_plan,
    choose_pit_plan,
    race_context,
    shift_plan,
)

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"


def obeys_limits(eng, track, season, cap, comps, pits, total) -> bool:
    """Every stint within the engine's tyre-life limit for its compound (and any cap)."""
    limits = eng._stint_limits_for(track, season, cap)
    bounds = [0, *pits, total]
    return all(bounds[i + 1] - bounds[i] <= limits.get(c, 10**9) for i, c in enumerate(comps))


def main(year: int, multicar: bool) -> None:
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    res = pd.read_parquet(PROC / "results.parquet")
    table = first_stop_table(pd.read_parquet(PROC / "race_laps.parquet"), dry)
    pace_hist = pd.read_csv(FIG / "race_pace_offsets.csv")
    params = TrafficParams(**json.loads((FIG / "multicar_params.json").read_text()))
    calls = pd.read_csv(FIG / f"multicar_forecast_{year}.csv")
    full = StrategyEngine.from_processed()
    rows = []
    for _, c in calls.iterrows():
        rnd, track = int(c["round"]), str(c["race"])
        actual = table[(table.year == year) & (table["round"] == rnd)].iloc[0]
        if pd.isna(actual.first_all):
            continue
        past = dry[(dry.year < year) | ((dry.year == year) & (dry["round"] < rnd))]
        eng = StrategyEngine.from_processed(as_of=(year, rnd))
        eng.total_laps_by_track[track] = full.total_laps_by_track[track]
        field = res[(res.year == year) & (res["round"] == rnd)][["driver", "team", "grid"]]
        hist = pace_hist[(pace_hist.year < year) | ((pace_hist.year == year) & (pace_hist["round"] < rnd))]
        ctx = race_context(eng, year, track, field, past, hist, cap=max_stint_laps(year, track))
        k = int(c["forecast"])
        if k not in ctx["plans"]:
            continue
        h = history_first_stop(table, year, rnd, track, ctx["total"])
        cap = max_stint_laps(year, track)
        comps, engine_pits = ctx["plans"][k]
        shifted = shift_plan(engine_pits, h, ctx["total"])
        a_comps, a_pits = anchored_plan(ctx, k, h)
        row = {"year": year, "round": rnd, "race": track, "dry": bool(actual.dry), "call": k,
               "actual": actual.first_all, "actual_green": actual.first_green, "history_lap": h,
               "engine": "-".join(map(str, engine_pits)), "engine_tyres": "-".join(comps),
               "history_shift": "-".join(map(str, shifted)),
               "history_shift_valid": obeys_limits(eng, track, year, cap, comps, shifted, ctx["total"]),
               "anchored": "-".join(map(str, a_pits)), "anchored_tyres": "-".join(a_comps)}
        if multicar:
            mc = choose_pit_plan(ctx, k, h, params, seed=rnd)
            row.update(multicar="-".join(map(str, mc["pit_laps"])), multicar_scores=json.dumps(mc["scores"]))
        rows.append(row)
        print({k2: v for k2, v in rows[-1].items() if k2 != "multicar_scores"}, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(FIG / f"pit_lap_fix_{year}.csv", index=False)
    methods = ["engine", "history_shift", "anchored"] + (["multicar"] if multicar else [])
    first = {m: t[m].astype(str).str.split("-").str[0].astype(float) for m in methods}
    d = t["dry"]
    print(f"\n{year}: first-stop error in laps over {int(d.sum())} dry races")
    for m, f in first.items():
        print(f"  {m:<14} {(f[d] - t.actual[d]).abs().mean():.1f}   (signed {(f[d] - t.actual[d]).mean():+.1f})")
    print(f"  moved plans breaking a tyre-life limit: {int((~t.history_shift_valid).sum())}/{len(t)}")


if __name__ == "__main__":
    main(int(sys.argv[1]), "--multicar" in sys.argv)
