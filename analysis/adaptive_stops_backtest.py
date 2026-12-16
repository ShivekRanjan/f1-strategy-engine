r"""Pitting under a safety car: does it make the engine's plans look like the field's? (METHODOLOGY §35)

For every race, the walk-forward engine with fixed pit laps and with the
pit-under-a-safety-car policy (sim/adaptive.py), against what the field did:

  * stop count and starting tyre: match the field's most common;
  * first stop: the engine's median first pit lap over its sampled races (with
    fixed laps, the planned lap) against the field's median first stop;
  * share of first stops under a safety car / VSC: the policy check, simulated
    against real.

Rule, fixed before results: the policy is switched on if, on 2024-25, it
improves first-stop error without losing stop-count or starting-tyre matches.
2026 is scored once.

    .venv\Scripts\python.exe analysis/adaptive_stops_backtest.py 2024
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
from f1se.models.pit_timing import first_stop_table  # noqa: E402
from f1se.sim.adaptive import realised_pit_laps  # noqa: E402
from f1se.sim.multicar_forecast import field_stops  # noqa: E402
from f1se.sim.simulate import Strategy, draw_scenarios  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"
NEUTRAL = "[4567]"   # safety car (4, 5) or VSC (6, 7) in the lap's track status


def real_first_stops(race_laps: pd.DataFrame) -> pd.DataFrame:
    """Per race: share of drivers' first stops (after lap 2) taken under a SC/VSC."""
    pits = race_laps[race_laps["is_pit_in_lap"].fillna(False) & (race_laps["lap_number"] > 2)]
    first = pits.sort_values("lap_number").groupby(["year", "round", "driver"]).head(1)
    first = first.assign(neutral=first["track_status"].astype(str).str.contains(NEUTRAL))
    return first.groupby(["year", "round"])["neutral"].mean().rename("field_sc_share").reset_index()


def main(year: int) -> None:
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    race_laps = pd.read_parquet(PROC / "race_laps.parquet")
    table = first_stop_table(race_laps, dry).merge(real_first_stops(race_laps), on=["year", "round"], how="left")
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
        total = eng._total_laps(track)
        row = {"year": year, "round": rnd, "race": track, "dry": bool(t.dry),
               "field_stops": field_stops(race)[0],
               "field_start": start.value_counts().idxmax() if len(start) else None,
               "field_first_stop": t.first_all, "field_sc_share": t.field_sc_share}
        sc_mask, _ = draw_scenarios(total, 3000, sc_model=eng._sc_model(track, 1.0, year), seed=7)
        for name, on in (("fixed", False), ("adaptive", True)):
            eng.use_adaptive_stops = on
            best = eng.recommend(track, season=year, n_runs=3000, max_stint_laps=cap,
                                 max_stops=3 if cap else 2)["best"]
            row[f"{name}_plan"] = "-".join(best["compounds"]) + "@" + "-".join(map(str, best["pit_laps"]))
            plan = Strategy(compounds=tuple(best["compounds"]), pit_laps=tuple(best["pit_laps"]))
            if not plan.pit_laps:
                row[f"{name}_first"], row[f"{name}_sc_share"] = np.nan, np.nan
                continue
            if on:
                pits = realised_pit_laps(plan, total, eng._pace_fn(track, total, True, year), sc_mask,
                                         pit_loss_s=eng._pit_loss(track),
                                         pit_loss_sc_s=round(eng._pit_loss(track) * 0.5, 1),
                                         max_stint=eng._stint_limits_for(track, year, cap),
                                         start_age=eng._start_age_for(year))[:, 0]
            else:
                pits = np.full(len(sc_mask), plan.pit_laps[0])
            row[f"{name}_first"] = float(np.median(pits))
            row[f"{name}_sc_share"] = float((sc_mask[np.arange(len(pits)), pits - 1] > 0).mean())
        rows.append(row)
        print(row, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(FIG / f"adaptive_stops_{year}.csv", index=False)
    summarise(out)


def summarise(t: pd.DataFrame) -> None:
    d = t[t.dry & (t.field_stops > 0)]
    print(f"\n{len(d)} dry races: stops / starting tyre / first-stop error (laps, signed) / first stops under SC-VSC")
    print(f"  {'field':<9}{'':>21}{d.field_sc_share.mean():>17.0%}")
    for name in ("fixed", "adaptive"):
        plan = d[f"{name}_plan"]
        comps = plan.str.split("@").str[0].str.split("-")
        stops = plan.str.split("@").str[1].str.split("-").str.len()
        err = d[f"{name}_first"] - d.field_first_stop
        print(f"  {name:<9}{int((stops == d.field_stops).sum()):>4}{int((comps.str[0] == d.field_start).sum()):>6}"
              f"   {err.abs().mean():5.1f} ({err.mean():+.1f}){d[f'{name}_sc_share'].mean():>12.0%}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summarise(pd.concat([pd.read_csv(FIG / f"adaptive_stops_{y}.csv") for y in sys.argv[2:]]))
    else:
        main(int(sys.argv[1]))
