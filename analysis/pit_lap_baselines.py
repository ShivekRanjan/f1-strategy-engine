r"""Does the engine pick the right pit lap, against the circuit's history? (METHODOLOGY §31)

The last step-1 baseline from the external review: "circuit-specific median pit
lap". The stop-count baselines (§27, §30) say nothing about *when*.

Target: the field's median first pit lap in each race (first pit-in lap per
driver; laps 1-2 excluded as damage stops). Also reported on stops made under
green flag only, since the engine plans for a green race and a safety car pulls
the field in early.

Predictions for the first stop, all walk-forward on 2026:
  * engine: the single-car engine's best plan (backtest_2026_full.csv);
  * forecaster: the plan the 2027 bot locks, the engine's best plan for the
    stop count the multi-car forecaster called;
  * last edition: the field's median first stop at this circuit's previous dry
    edition, as a share of race distance;
  * circuit history: the median of that share over all earlier dry editions here;
  * all races: the median share over every earlier race (no circuit knowledge).
The circuit baselines fall back to "all races" at a circuit with no dry history.

    .venv\Scripts\python.exe analysis/pit_lap_baselines.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.sim.multicar_forecast import field_stops  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"
PLANS = FIG / "pit_lap_forecaster_plans_2026.csv"


def first_stops(rl: pd.DataFrame, dry: pd.DataFrame) -> pd.DataFrame:
    """Per race: total laps, the field's median first pit lap (all / green only),
    and whether it was dry enough to count (the field's dry stop count > 0)."""
    pits = rl[rl["is_pit_in_lap"].fillna(False) & (rl["lap_number"] > 2)]
    first = pits.sort_values("lap_number").groupby(["year", "round", "driver"]).head(1)
    # no safety car (4, 5) or VSC (6, 7) on the pit lap; local yellows still count as racing
    green = first[~first["track_status"].astype(str).str.contains("[4567]")]
    out = rl.groupby(["year", "round"]).agg(event_name=("event_name", "first"),
                                            total=("lap_number", "max")).reset_index()
    out = out.merge(first.groupby(["year", "round"])["lap_number"].median().rename("first_all"),
                    on=["year", "round"], how="left")
    out = out.merge(green.groupby(["year", "round"])["lap_number"].median().rename("first_green"),
                    on=["year", "round"], how="left")
    dry_mode = {k: field_stops(g)[0] for k, g in dry.groupby(["year", "round"])}
    out["dry"] = [dry_mode.get((y, r), 0) > 0 for y, r in zip(out["year"], out["round"])]
    out["share"] = out["first_all"] / out["total"]
    return out


def baselines(races: pd.DataFrame, year: int, rnd: int, track: str, total: int) -> dict:
    past = races[((races.year < year) | ((races.year == year) & (races["round"] < rnd)))
                 & races.dry & races.share.notna()]
    allr = float(past["share"].median()) * total
    here = past[past.event_name == track].sort_values(["year", "round"])
    return {"last_edition": here["share"].iloc[-1] * total if len(here) else allr,
            "circuit_history": float(here["share"].median()) * total if len(here) else allr,
            "all_races": allr}


def forecaster_plans() -> pd.DataFrame:
    """First pit lap of the plan the bot would lock, per 2026 race (slow: one
    walk-forward engine build per race, so cached to a CSV)."""
    if PLANS.exists():
        return pd.read_csv(PLANS)
    from f1se.data.race_rules import max_stint_laps
    from f1se.engine import StrategyEngine
    from f1se.sim.multicar_forecast import candidate_plans

    calls = pd.read_csv(FIG / "multicar_forecast_2026.csv")
    full = StrategyEngine.from_processed()
    rows = []
    for _, r in calls.iterrows():
        eng = StrategyEngine.from_processed(as_of=(2026, int(r["round"])))
        eng.total_laps_by_track[r.race] = full.total_laps_by_track[r.race]
        plans = candidate_plans(eng, r.race, 2026, max_stint_laps(2026, r.race))
        pits = plans.get(int(r.forecast), (None, []))[1]
        rows.append({"round": int(r["round"]), "race": r.race, "call": int(r.forecast),
                     "pit_laps": "-".join(map(str, pits))})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(PLANS, index=False)
    return t


def main() -> None:
    rl = pd.read_parquet(PROC / "race_laps.parquet")
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    races = first_stops(rl, dry)
    eng = pd.read_csv(FIG / "backtest_2026_full.csv").set_index("round")
    fc = forecaster_plans().set_index("round")

    def first(s) -> float:
        return float(str(s).split("-")[0]) if isinstance(s, str) and s else np.nan

    rows = []
    for _, r in races[races.year == 2026].iterrows():
        if r["round"] not in eng.index or pd.isna(r.first_all):
            continue
        rows.append({"round": int(r["round"]), "race": r.event_name, "total": int(r.total),
                     "actual": r.first_all, "actual_green": r.first_green,
                     "engine": first(eng.loc[r["round"], "engine_pit_laps"]),
                     "forecaster": first(fc.loc[r["round"], "pit_laps"]) if r["round"] in fc.index else np.nan,
                     **baselines(races, 2026, int(r["round"]), r.event_name, int(r.total))})
    t = pd.DataFrame(rows)
    t.to_csv(FIG / "pit_lap_baselines_2026.csv", index=False)
    print(t.round(1).to_string(index=False))
    cols = ["engine", "forecaster", "last_edition", "circuit_history", "all_races"]
    print(f"\n2026 first pit lap, mean absolute error in laps ({len(t)} races):")
    print(f"  {'':<16}{'all stops':>10}{'green only':>12}")
    for c in cols:
        g = t.dropna(subset=["actual_green", c])
        print(f"  {c:<16}{(t[c] - t.actual).abs().mean():>10.1f}{(g[c] - g.actual_green).abs().mean():>12.1f}")
    d = ((t.engine - t.actual).abs() - (t.circuit_history - t.actual).abs()).to_numpy()
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
    print(f"  engine minus circuit history: {d.mean():+.1f} laps (95% bootstrap "
          f"{np.percentile(boot, 2.5):+.1f} to {np.percentile(boot, 97.5):+.1f})")

    # the baselines alone on the development seasons, for stability
    dev = []
    for _, r in races[races.year.isin([2024, 2025]) & races.dry & races.first_all.notna()].iterrows():
        b = baselines(races, int(r.year), int(r["round"]), r.event_name, int(r.total))
        dev.append({k: abs(v - r.first_all) for k, v in b.items()})
    dev = pd.DataFrame(dev)
    print(f"\n2024-25 dry races ({len(dev)}), baselines only: "
          + ", ".join(f"{c} {dev[c].mean():.1f}" for c in dev.columns))


if __name__ == "__main__":
    main()
