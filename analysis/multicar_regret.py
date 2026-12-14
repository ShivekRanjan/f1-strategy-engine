r"""With traffic, which stop count wins positions, and what did each choice cost? (§28)

A model-based counterfactual on the 2026 season. For each race, the
walk-forward engine (built from earlier races only) proposes its best one-stop
and best two-stop plan. Then, for every classified driver, the race is
replayed through the multi-car simulator three times with that driver on:
their actual strategy, the engine's one-stop, and the engine's two-stop.
Everyone else races exactly as they did, under the safety cars that actually
happened. Pace is each car's free-air pace from that race (oracle), so this
asks "given how the race went, which plan would have finished higher?".

Nobody raced the alternatives, so every number here is the simulator's
estimate, not an observation.

    .venv\Scripts\python.exe analysis/multicar_regret.py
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

from multicar_replay import PROC, race_inputs  # noqa: E402

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.data.race_rules import max_stint_laps  # noqa: E402
from f1se.eda import estimate_pit_loss  # noqa: E402
from f1se.engine import StrategyEngine  # noqa: E402
from f1se.models.overtaking import OvertakingPrior  # noqa: E402
from f1se.sim.multicar import Car, TrafficParams, simulate_field  # noqa: E402

FIG = PROJECT_ROOT / "analysis" / "figures"
SEEDS = 12


def expected_positions(inp, params, driver, plan) -> float:
    """Mean finishing position of ``driver`` on ``plan`` (compounds, pit laps)."""
    pos = []
    for s in range(SEEDS):
        cars = []
        for c in inp["cars"]:
            comps, pits = (plan if c["driver"] == driver else (c["compounds"], c["pit_laps"]))
            cars.append(Car(c["driver"], c["grid"], c["pace_offset"], list(comps), list(pits), c["retire_lap"]))
        out = simulate_field(cars, inp["total"], inp["base"], pit_loss=inp["pit_loss"], states=inp["states"],
                             difficulty=inp["difficulty"], params=params, rng=np.random.default_rng(s))
        pos.append(out[driver]["position"])
    return float(np.mean(pos))


def engine_plans(rnd: int, track: str, total: int) -> dict[int, tuple]:
    """The walk-forward engine's best plan at each stop count (missing if infeasible)."""
    eng = StrategyEngine.from_processed(as_of=(2026, rnd))
    eng.total_laps_by_track[track] = total
    cap = max_stint_laps(2026, track)
    plans = {}
    for k in (1, 2):
        try:
            rec = eng.recommend(track, season=2026, n_runs=2000, max_stops=k, top_k=64, max_stint_laps=cap)
        except ValueError:
            continue
        cands = [p for p in rec["shortlist"] if p["n_stops"] == k]
        if cands:
            plans[k] = (list(cands[0]["compounds"]), list(cands[0]["pit_laps"]))
    return plans


def main() -> None:
    params = TrafficParams(**json.loads((FIG / "multicar_params.json").read_text()))
    rl, dry, res = (pd.read_parquet(PROC / f"{f}.parquet") for f in ("race_laps", "dry_laps", "results"))
    pit = estimate_pit_loss(rl)
    full = StrategyEngine.from_processed()
    engine_calls = pd.read_csv(FIG / "backtest_2026_full.csv").set_index("round")["engine_stops"]
    field_calls = pd.read_csv(FIG / "backtest_2026_full.csv").set_index("round")["field_stops"]

    rows, races = [], []
    for rnd in sorted(int(r) for r in rl[rl.year == 2026]["round"].unique()):
        diff = OvertakingPrior.from_results(res[(res.year < 2026) | ((res.year == 2026) & (res["round"] < rnd))]).difficulty
        inp = race_inputs(2026, rnd, rl, dry, res, pit, diff)
        if inp is None or inp["track"] not in full.total_laps_by_track:
            continue
        plans = engine_plans(rnd, inp["track"], full.total_laps_by_track[inp["track"]])
        for c in inp["cars"]:
            if c["retire_lap"] is not None:
                continue
            e = {"actual": expected_positions(inp, params, c["driver"], (c["compounds"], c["pit_laps"]))}
            for k, plan in plans.items():
                e[f"{k}stop"] = expected_positions(inp, params, c["driver"], plan)
            best = min(e.values())
            rows.append({"round": rnd, "race": inp["track"], "driver": c["driver"],
                         "actual_stops": len(c["pit_laps"]), **e, "regret_actual": e["actual"] - best})
        r = pd.DataFrame([x for x in rows if x["round"] == rnd])
        if {"1stop", "2stop"} <= set(r.columns) and r["1stop"].notna().any() and r["2stop"].notna().any():
            gain = float((r["2stop"] - r["1stop"]).mean())     # >0: one stop finishes higher
            call = 1 if gain > 0 else 2
        else:
            gain, call = np.nan, (2 if 2 in plans else 1)
        races.append({"round": rnd, "race": inp["track"], "field": int(field_calls.get(rnd, -1)),
                      "free_air_engine": int(engine_calls.get(rnd, -1)), "with_traffic": call,
                      "positions_one_stop_gains": round(gain, 2) if gain == gain else None})
        print(races[-1], flush=True)

    t, d = pd.DataFrame(races), pd.DataFrame(rows)
    print(f"\nstop count matching the field, 2026 ({len(t)} races):")
    print(f"  free-air engine  {int((t.free_air_engine == t.field).sum())}/{len(t)}")
    print(f"  with traffic     {int((t.with_traffic == t.field).sum())}/{len(t)}")
    print(f"  always one stop  {int((t.field == 1).sum())}/{len(t)}")
    print(f"\nregret of the strategies actually raced (model estimate): mean {d.regret_actual.mean():.2f} positions; "
          f"{100 * (d.regret_actual > 0.5).mean():.0f}% of drivers could have gained half a place or more")
    t.to_csv(FIG / "multicar_regret_races.csv", index=False)
    d.to_csv(FIG / "multicar_regret_drivers.csv", index=False)


if __name__ == "__main__":
    main()
