r"""What would the engine's own pre-race plan have cost a team, in places? (METHODOLOGY §38)

The §28 hindsight replay: every finishing driver of a dry race is put through
the multi-car simulator on a different plan while everyone else races as they
did, under the neutralisations that happened, at each car's real pace. Plans:

  * actual    : what the team raced;
  * engine    : the walk-forward engine's recommendation (earlier races only);
  * locked    : the plan the bot records, the engine's plan at that stop count
                whose first stop is nearest the circuit's usual first stop (§32);
  * baseline  : medium to hard, stopping on the circuit's usual first-stop lap;
  * engine_react / locked_react : the same plans, but reacting to the safety
                cars and VSCs that happened the way teams do (sim/adaptive.py,
                2-lap window), deciding with the engine's own pre-race model.
                Teams' actual strategies already contain their reactions; a
                fixed plan doesn't, which biases the plain comparison (§39).

Pre-race plans are judged on a race as it happened, so this is the regret of
choosing them, given that race; it uses no future information to choose.

    .venv\Scripts\python.exe analysis/engine_regret.py 2024
    .venv\Scripts\python.exe analysis/engine_regret.py summary 2024 2025 2026
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from multicar_regret import expected_positions  # noqa: E402
from multicar_replay import PROC, race_inputs  # noqa: E402

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.data.race_rules import max_stint_laps  # noqa: E402
from f1se.eda import estimate_pit_loss  # noqa: E402
from f1se.engine import StrategyEngine  # noqa: E402
from f1se.models.overtaking import OvertakingPrior  # noqa: E402
from f1se.models.pit_timing import first_stop_table, history_first_stop  # noqa: E402
from f1se.sim.adaptive import realised_pit_laps  # noqa: E402
from f1se.sim.multicar import TrafficParams  # noqa: E402
from f1se.sim.simulate import Strategy  # noqa: E402

FIG = PROJECT_ROOT / "analysis" / "figures"
PLANS = ("actual", "engine", "locked", "baseline", "engine_react", "locked_react")


def pre_race_plans(year: int, rnd: int, track: str, total: int, usual: float, states) -> dict:
    eng = StrategyEngine.from_processed(as_of=(year, rnd))
    eng.total_laps_by_track[track] = total
    cap = max_stint_laps(year, track)
    rec = eng.recommend(track, season=year, n_runs=3000, max_stint_laps=cap, max_stops=3 if cap else 2, top_k=64)
    best = rec["best"]
    stops = len(best["pit_laps"])
    same = [p for p in rec["shortlist"] if p["n_stops"] == stops]
    locked = min(same, key=lambda p: (abs(p["pit_laps"][0] - usual), p["rank"])) if stops and same else best
    plans = {"engine": (list(best["compounds"]), list(best["pit_laps"])),
             "locked": (list(locked["compounds"]), list(locked["pit_laps"]))}
    loss = eng._pit_loss(track)
    pace = eng._pace_fn(track, total, True, year)
    for name in ("engine", "locked"):
        comps, pits = plans[name]
        if pits:
            real = realised_pit_laps(Strategy(tuple(comps), tuple(pits)), total, pace, states[None, :],
                                     pit_loss_s=loss, pit_loss_sc_s=round(loss * 0.5, 1),
                                     max_stint=eng._stint_limits_for(track, year, cap),
                                     start_age=eng._start_age_for(year))[0]
            plans[f"{name}_react"] = (comps, [int(x) for x in real])
        else:
            plans[f"{name}_react"] = plans[name]
    stop = int(round(usual))
    if 1 <= stop < total and (cap is None or max(stop, total - stop) <= cap):
        plans["baseline"] = (["MEDIUM", "HARD"], [stop])
    return plans


def main(year: int) -> None:
    params = TrafficParams(**json.loads((FIG / "multicar_params.json").read_text()))
    rl, dry, res = (pd.read_parquet(PROC / f"{f}.parquet") for f in ("race_laps", "dry_laps", "results"))
    pit = estimate_pit_loss(rl)
    table = first_stop_table(rl, dry)
    rows = []
    for rnd in sorted(int(r) for r in rl[rl.year == year]["round"].unique()):
        t = table[(table.year == year) & (table["round"] == rnd)]
        if t.empty or not bool(t.dry.iloc[0]):
            continue
        prior = res[(res.year < year) | ((res.year == year) & (res["round"] < rnd))]
        inp = race_inputs(year, rnd, rl, dry, res, pit, OvertakingPrior.from_results(prior).difficulty)
        if inp is None:
            continue
        usual = history_first_stop(table, year, rnd, inp["track"], inp["total"])
        plans = pre_race_plans(year, rnd, inp["track"], inp["total"], usual,
                               np.asarray(inp["states"], dtype=np.int8))
        for c in inp["cars"]:
            if c["retire_lap"] is not None:
                continue
            row = {"year": year, "round": rnd, "race": inp["track"], "driver": c["driver"],
                   "actual": expected_positions(inp, params, c["driver"], (c["compounds"], c["pit_laps"]))}
            for name, plan in plans.items():
                row[name] = expected_positions(inp, params, c["driver"], plan)
            row.update({f"{k}_plan": "-".join(v[0]) + "@" + "-".join(map(str, v[1])) for k, v in plans.items()})
            rows.append(row)
        print(year, rnd, inp["track"], {k: "-".join(v[0]) + "@" + "-".join(map(str, v[1])) for k, v in plans.items()},
              flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(FIG / f"engine_regret_{year}.csv", index=False)
    summarise(out)


def summarise(t: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    for period, years in (("2024-25", [2024, 2025]), ("2026", [2026])):
        d = t[t.year.isin(years)].dropna(subset=["engine", "locked", "baseline"])
        if d.empty:
            continue
        print(f"\n{period}: {d[['year', 'round']].drop_duplicates().shape[0]} dry races, {len(d)} driver-races (each finisher, once per race)")
        print("  mean finishing position (simulated):  "
              + "  ".join(f"{p} {d[p].mean():.2f}" for p in PLANS))
        races = d.groupby(["year", "round"])
        for a, b in (("engine", "actual"), ("locked", "actual"), ("baseline", "actual"),
                     ("engine", "baseline"), ("locked", "baseline"),
                     ("engine_react", "actual"), ("locked_react", "actual")):
            per = races.apply(lambda g, a=a, b=b: (g[a] - g[b]).mean()).to_numpy()
            boot = [rng.choice(per, len(per)).mean() for _ in range(4000)]
            lo, hi = np.percentile(boot, [5, 95])
            print(f"  {a:>8} vs {b:<8} {per.mean():+.2f} places ({lo:+.2f} to {hi:+.2f}); "
                  f"worse in {int((per > 0).sum())} of {len(per)} races")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summarise(pd.concat([pd.read_csv(FIG / f"engine_regret_{y}.csv") for y in sys.argv[2:]]))
    else:
        main(int(sys.argv[1]))
