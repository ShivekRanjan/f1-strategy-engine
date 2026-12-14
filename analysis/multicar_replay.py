r"""Does modelling traffic reproduce real finishing orders? (METHODOLOGY §28)

Replays real races through the multi-car simulator with what actually
happened fed in: the grid, every car's pit laps and compounds, retirements and
the real safety-car/VSC laps. Pace is measured from the race itself, from
free-air laps only (more than 2 s to the car ahead), so it is oracle pace: the
question here is only whether the traffic mechanics turn those inputs into
the right finishing order.

Compared, as mean absolute error in finishing position over classified cars:
  * grid order;
  * free air: every car's own race time with no interaction (what the
    single-car engine assumes);
  * traffic, with settings fitted on 2023-25 and judged on 2026.

    .venv\Scripts\python.exe analysis/multicar_replay.py
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT  # noqa: E402
from f1se.eda import estimate_pit_loss  # noqa: E402
from f1se.models.overtaking import OvertakingPrior  # noqa: E402
from f1se.sim.multicar import GREEN, SC, VSC, Car, TrafficParams, simulate_field  # noqa: E402

PROC = PROJECT_ROOT / "data" / "processed"
FUEL_S_PER_KG, START_FUEL = 0.03, 110.0
SEEDS = 12


def race_inputs(year, rnd, rl, dry, res, pit_loss, difficulty):
    """Everything the replay needs for one race, or None if it can't be built."""
    laps = rl[(rl.year == year) & (rl["round"] == rnd)].copy()
    r = res[(res.year == year) & (res["round"] == rnd)]
    d = dry[(dry.year == year) & (dry["round"] == rnd)]
    if laps.empty or r.empty or d.empty:
        return None
    total = int(laps.lap_number.max())
    track = str(laps.event_name.iloc[0])

    # neutralisation per lap: the status most of the field ran under
    st = laps.groupby("lap_number").track_status.apply(
        lambda s: SC if (s.astype(str).str.contains("4|5")).mean() > 0.5
        else VSC if (s.astype(str).str.contains("6|7")).mean() > 0.5 else GREEN)
    states = np.array([st.get(i, GREEN) for i in range(1, total + 1)])

    # shared pace: this race's median-stint slope per compound + fuel, no base
    from f1se.eda import fit_stint_slopes
    sl = fit_stint_slopes(d.dropna(subset=["tyre_life", "lap_time_fuel_corr_s"]).assign(race=track))
    slope = sl.groupby("compound").slope_s_per_lap.median().clip(lower=0).to_dict() if len(sl) else {}

    # fresh-tyre gaps between compounds, measured car against car on the same
    # lap of this race (models/compound_pace.py); medium is the reference
    from f1se.models.compound_pace import race_offsets
    offset = race_offsets(d)

    def base(comp, age, lap):
        return (offset.get(comp, 0.0) + slope.get(comp, 0.05) * age
                + FUEL_S_PER_KG * START_FUEL * max(total - lap, 0) / total)

    # gaps to the car ahead from cumulative lap times
    laps["lt"] = laps.lap_time_s.fillna(laps.groupby("driver").lap_time_s.transform("median"))
    laps = laps.sort_values(["driver", "lap_number"])
    laps["cum"] = laps.groupby("driver").lt.cumsum()
    laps["gap_ahead"] = laps.groupby("lap_number").cum.transform(
        lambda c: c.sort_values().diff().reindex(c.index)).fillna(np.inf)   # leader: free air

    cars = []
    for _, row in r.iterrows():
        drv = row.driver
        mine = laps[laps.driver == drv]
        if mine.empty:
            continue
        pits = sorted(int(x) for x in mine[mine.is_pit_in_lap.fillna(False)].lap_number)
        comp_by_stint = d[d.driver == drv].groupby("stint").compound.first().astype(str).tolist()
        while len(comp_by_stint) < len(pits) + 1:
            comp_by_stint.append(comp_by_stint[-1] if comp_by_stint else "MEDIUM")
        clean = d[d.driver == drv].merge(mine[["lap_number", "gap_ahead"]], on="lap_number")
        free = clean[clean.gap_ahead > 2.0]
        use = free if len(free) >= 5 else clean
        if use.empty:
            continue
        resid = use.lap_time_s - np.array([base(c, a, lp) for c, a, lp in
                                           zip(use.compound.astype(str), use.tyre_life, use.lap_number)])
        status = str(row.status)
        classified = "Finished" in status or "Lap" in status
        grid = int(row.grid) if pd.notna(row.grid) and row.grid > 0 else 25
        cars.append(dict(driver=drv, grid=grid, pace_offset=float(np.median(resid)),
                         compounds=comp_by_stint[:len(pits) + 1], pit_laps=pits,
                         retire_lap=None if classified else int(mine.lap_number.max()),
                         actual=row.position if classified else None))
    if len(cars) < 10:
        return None
    return dict(year=year, rnd=rnd, track=track, total=total, states=states, base=base,
                pit_loss=pit_loss.get(track, pit_loss.get("_global", 22.0)),
                difficulty=difficulty.get(track, 0.5), cars=cars)


def position_error(inp, params: TrafficParams, seeds=SEEDS) -> float:
    """Mean |predicted - actual| position over classified cars, averaged over seeds."""
    errs = []
    for s in range(seeds):
        cars = [Car(c["driver"], c["grid"], c["pace_offset"], list(c["compounds"]),
                    list(c["pit_laps"]), c["retire_lap"]) for c in inp["cars"]]
        out = simulate_field(cars, inp["total"], inp["base"], pit_loss=inp["pit_loss"],
                             states=inp["states"], difficulty=inp["difficulty"], params=params,
                             rng=np.random.default_rng(s))
        errs.append(_err(inp, {k: v["time"] for k, v in out.items() if v["finished"]}))
    return float(np.mean(errs))


def _err(inp, score: dict) -> float:
    act = {c["driver"]: c["actual"] for c in inp["cars"] if c["actual"] is not None and c["driver"] in score}
    if len(act) < 5:
        return np.nan
    pred_rank = pd.Series({k: score[k] for k in act}).rank()
    act_rank = pd.Series(act).rank()
    return float((pred_rank - act_rank).abs().mean())


def grid_error(inp) -> float:
    return _err(inp, {c["driver"]: c["grid"] for c in inp["cars"]})


def main() -> None:
    rl = pd.read_parquet(PROC / "race_laps.parquet")
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    res = pd.read_parquet(PROC / "results.parquet")
    # Pit loss is a property of the pit lane; pooled here (the replay's inputs
    # are oracle by design). Overtaking difficulty uses only earlier races.
    pit = estimate_pit_loss(rl)
    inputs = {}
    for (y, r) in sorted(rl[["year", "round"]].drop_duplicates().itertuples(index=False)):
        diff = OvertakingPrior.from_results(res[(res.year < y) | ((res.year == y) & (res["round"] < r))]).difficulty
        inp = race_inputs(int(y), int(r), rl, dry, res, pit, diff)
        if inp:
            inputs[(int(y), int(r))] = inp
    dev = [k for k in inputs if k[0] < 2026]
    test = [k for k in inputs if k[0] == 2026]
    print(f"races: {len(dev)} development (2023-25), {len(test)} test (2026)\n")

    grid = dict(pass_threshold=(0.3, 0.6, 1.0, 1.5), dirty_air_s=(0.0, 0.15, 0.3), min_gap=(0.2, 0.4, 0.8))
    best = None
    for vals in itertools.product(*grid.values()):
        p = TrafficParams(**dict(zip(grid, vals)))
        e = np.nanmean([position_error(inputs[k], p, seeds=4) for k in dev])
        if best is None or e < best[1]:
            best = (p, e)
    fitted = best[0]
    import dataclasses
    import json
    (PROJECT_ROOT / "analysis" / "figures" / "multicar_params.json").write_text(
        json.dumps(dataclasses.asdict(fitted), indent=2) + "\n")
    print(f"fitted on 2023-25: pass_threshold {fitted.pass_threshold}, dirty_air {fitted.dirty_air_s}, "
          f"min_gap {fitted.min_gap}\n")

    for name, keys in (("2023-25 (fitted here)", dev), ("2026 (test)", test)):
        g = np.nanmean([grid_error(inputs[k]) for k in keys])
        fa = np.nanmean([position_error(inputs[k], TrafficParams.free_air(), seeds=1) for k in keys])
        tr = np.nanmean([position_error(inputs[k], fitted) for k in keys])
        print(f"{name}: mean position error  grid {g:.2f}   free air {fa:.2f}   traffic {tr:.2f}")

    rows = [{"year": k[0], "round": k[1], "race": inputs[k]["track"], "grid": grid_error(inputs[k]),
             "free_air": position_error(inputs[k], TrafficParams.free_air(), seeds=1),
             "traffic": position_error(inputs[k], fitted)} for k in test]
    t = pd.DataFrame(rows)
    print("\n2026 per race:\n" + t.round(2).to_string(index=False))
    print(f"\ntraffic beats free air in {int((t.traffic < t.free_air).sum())}/{len(t)} races of 2026")
    t.to_csv(PROJECT_ROOT / "analysis" / "figures" / "multicar_replay_2026.csv", index=False)


if __name__ == "__main__":
    main()
