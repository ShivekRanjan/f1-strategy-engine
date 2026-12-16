r"""Safety car out: did each car pit, and what did the engine say? (METHODOLOGY §36)

For every safety car and VSC in a dry race, every running car's state at the
moment it came out (tyre, tyre age, stops so far, laps left), whether the car
pitted in the first two laps under it, and the walk-forward engine's
pit-now-or-stay-out margin (sim/inrace.py:pit_now_margin), built only from
earlier races. Scored by analysis/sc_pit_score.py.

    .venv\Scripts\python.exe analysis/sc_pit_decisions.py 2024
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.data.race_rules import max_stint_laps  # noqa: E402
from f1se.engine import StrategyEngine  # noqa: E402
from f1se.sim.inrace import RaceState, pit_now_margin  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FIG = PROJECT_ROOT / "analysis" / "figures"


def episodes(race: pd.DataFrame) -> list[tuple[int, int]]:
    """(first lap, 2 = safety car / 1 = VSC) for each neutralisation, red flags skipped."""
    st = race.assign(s=race["track_status"].astype(str)).groupby("lap_number")["s"]
    sc = st.apply(lambda s: s.str.contains("4").mean() > 0.5)
    vsc = st.apply(lambda s: s.str.contains("[67]").mean() > 0.5)
    red = st.apply(lambda s: s.str.contains("5").mean() > 0.5)
    neutral = (sc | vsc).reindex(range(1, int(race["lap_number"].max()) + 1), fill_value=False)
    out, prev = [], False
    for lap, on in neutral.items():
        if on and not prev:
            run = neutral.loc[lap:lap + 3]
            if not red.reindex(run.index, fill_value=False).any():
                out.append((int(lap), 2 if sc.get(lap, False) else 1))
        prev = on
    return out


def car_state(dry: pd.DataFrame, rl: pd.DataFrame, lap: int) -> dict | None:
    """One driver's state after lap ``lap - 1``, from their last clean lap."""
    seen = dry[dry["lap_number"] <= lap - 1]
    if seen.empty:
        return None
    last = seen.iloc[-1]
    gap = lap - 1 - int(last["lap_number"])
    pitted_since = rl[(rl["lap_number"] > last["lap_number"]) & (rl["lap_number"] <= lap - 1)
                      & rl["is_pit_in_lap"].fillna(False)]
    if gap > 5 or not pitted_since.empty or (rl["lap_number"] == lap - 1).sum() == 0:
        return None
    stints = seen.groupby("stint", observed=True)["compound"].first().astype(str).tolist()
    return {"compound": str(last["compound"]), "tyre_age": int(last["tyre_life"]) + gap,
            "stops": len(stints) - 1, "stints": tuple(stints)}


def main(year: int) -> None:
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    race_laps = pd.read_parquet(PROC / "race_laps.parquet")
    rows = []
    for rnd in sorted(int(r) for r in dry[dry.year == year]["round"].unique()):
        rl = race_laps[(race_laps.year == year) & (race_laps["round"] == rnd)]
        d = dry[(dry.year == year) & (dry["round"] == rnd)].sort_values("lap_number")
        track = str(d["event_name"].iloc[0])
        total = int(rl["lap_number"].max())
        eps = [(lap, kind) for lap, kind in episodes(rl) if 3 <= lap <= total - 3]
        if not eps:
            continue
        eng = StrategyEngine.from_processed(as_of=(year, rnd))
        eng.total_laps_by_track[track] = total
        pace = eng._pace_fn(track, total, True, year)
        sc = eng._sc_model(track, 1.0, year)
        loss = eng._pit_loss(track)
        limits = eng._stint_limits_for(track, year, max_stint_laps(year, track))
        for lap, kind in eps:
            for drv, dd in d.groupby("driver", observed=True):
                s = car_state(dd, rl[rl.driver == drv], lap)
                if s is None or s["compound"] not in ("SOFT", "MEDIUM", "HARD"):
                    continue
                mine = rl[(rl.driver == drv) & rl["lap_number"].between(lap, lap + 1)]
                state = RaceState(total, lap - 1, s["compound"], s["tyre_age"],
                                  tuple(set(s["stints"])), stints_used=s["stints"])
                try:
                    m = pit_now_margin(state, pace, neutral=kind, sc_model=sc, pit_loss_s=loss,
                                       pit_loss_sc_s=round(loss * 0.5, 1), max_stint=limits,
                                       pit_grid_step=3, seed=lap)
                except ValueError:
                    m = None
                if m is None:
                    continue
                rows.append({"year": year, "round": rnd, "race": track, "lap": lap, "total": total,
                             "kind": "SC" if kind == 2 else "VSC", "driver": drv, **{k: s[k] for k in
                             ("compound", "tyre_age", "stops")},
                             "pitted": bool(mine["is_pit_in_lap"].fillna(False).any()),
                             "margin_s": m["margin_s"], "discount_s": m["discount_s"],
                             "p_quicker": m["p_pit_now_quicker"]})
        print(year, rnd, track, len(eps), "episodes,", len(rows), "decisions so far", flush=True)
    pd.DataFrame(rows).to_csv(FIG / f"sc_pit_decisions_{year}.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]))
