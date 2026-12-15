r"""Does the engine pick the field's starting tyre and stop timing? (METHODOLOGY §33)

The engine's race time doesn't depend on stint order, so it was indifferent
between "soft first, stop early" and "hard first, stop late". Two measured
effects are added (models/start_effect.py): the starting compound's lap-1
time, and an early-heavy safety-car hazard. Four versions of the walk-forward
engine, each race built only from earlier races, are scored against what the
field did:

  * starting tyre: the engine's matches the compound most of the field started on;
  * first pit lap: error against the field's median first stop (dry races);
  * stop count: matches the field's most common stop count (must not get worse).

Rule, fixed before results: a version is adopted if on 2024-25 it improves
starting-tyre match and first-stop error without losing stop-count matches;
of those that qualify, the one with the lowest first-stop error. 2026 scored once.

    .venv\Scripts\python.exe analysis/engine_start_backtest.py 2024
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.data.race_rules import max_stint_laps  # noqa: E402
from f1se.engine import StrategyEngine  # noqa: E402
from f1se.models.pit_timing import first_stop_table  # noqa: E402
from f1se.sim.multicar_forecast import field_stops  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"
VERSIONS = {"base": (False, False), "start": (True, False), "sc_phase": (False, True), "both": (True, True)}


def main(year: int) -> None:
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    table = first_stop_table(pd.read_parquet(PROC / "race_laps.parquet"), dry)
    full = StrategyEngine.from_processed()
    rows = []
    for rnd in sorted(int(r) for r in dry[dry.year == year]["round"].unique()):
        race = dry[(dry.year == year) & (dry["round"] == rnd)]
        track = str(race["event_name"].iloc[0])
        if track not in full.total_laps_by_track:
            continue
        t = table[(table.year == year) & (table["round"] == rnd)].iloc[0]
        start = race[race.stint == 1].groupby("driver", observed=True)["compound"].first().astype(str)
        eng = StrategyEngine.from_processed(as_of=(year, rnd))
        eng.total_laps_by_track[track] = full.total_laps_by_track[track]
        cap = max_stint_laps(year, track)
        row = {"year": year, "round": rnd, "race": track, "dry": bool(t.dry),
               "field_stops": field_stops(race)[0],
               # a wet start leaves no dry first stint: no starting tyre to match
               "field_start": start.value_counts().idxmax() if len(start) else None,
               "field_first_stop": t.first_all}
        for name, (se, ph) in VERSIONS.items():
            eng.use_start_effect, eng.use_sc_phase = se, ph
            best = eng.recommend(track, season=year, n_runs=3000, max_stint_laps=cap,
                                 max_stops=3 if cap else 2)["best"]
            row[f"{name}_plan"] = "-".join(best["compounds"]) + "@" + "-".join(map(str, best["pit_laps"]))
        rows.append(row)
        print(row, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(FIG / f"engine_start_{year}.csv", index=False)
    summarise(out)


def summarise(t: pd.DataFrame) -> None:
    d = t[t.dry & (t.field_stops > 0)]
    print(f"\n{len(d)} dry races: stop count / starting tyre / first-stop error (laps, signed)")
    for name in VERSIONS:
        plan = d[f"{name}_plan"]
        comps = plan.str.split("@").str[0].str.split("-")
        pits = plan.str.split("@").str[1].str.split("-")
        stops = pits.str.len()
        first = pits.str[0].astype(float)
        err = first - d.field_first_stop
        print(f"  {name:<9} {int((stops == d.field_stops).sum()):>3} {int((comps.str[0] == d.field_start).sum()):>4}"
              f"   {err.abs().mean():5.1f} ({err.mean():+.1f})")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summarise(pd.concat([pd.read_csv(FIG / f"engine_start_{y}.csv") for y in sys.argv[2:]]))
    else:
        main(int(sys.argv[1]))
