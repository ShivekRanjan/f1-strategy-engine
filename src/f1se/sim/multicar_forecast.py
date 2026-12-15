"""Pre-race stop-count forecast with traffic (METHODOLOGY §29).

The §28 counterfactual showed traffic is what the single-car engine was
missing, but it ran on hindsight: true race pace, the safety cars that
happened, rivals' real strategies. This makes the same call from what is
known before the race:

* **pace**: each car's offset predicted from its qualifying grid slot and its
  driver's and team's recent race pace (``predict_pace``), fitted on earlier
  races only;
* **neutralisations**: sampled per run from the engine's per-track SC/VSC model;
* **rivals**: each one-stops or two-stops in the share the field used at this
  circuit last time, on the engine's best plan for that stop count, with pit
  laps jittered so the field doesn't stop in lockstep.

For every car the race is run with that car on the one-stop and on the
two-stop, other draws held equal (common random numbers), and the call is the
stop count that gains places on average across the field, the same rule as
the counterfactual.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from f1se.sim.multicar import SC, Car, TrafficParams, simulate_field

PACE_FEATURES = ("g", "drv_recent", "team_recent")
PACE_CLIP = 3.0          # s/lap: measured paces beyond this are data artefacts
HALFLIFE = 3             # races, for recent driver/team pace


def pace_features(history: pd.DataFrame) -> pd.DataFrame:
    """Add grid and recent-pace features to a race-pace table (rows: year,
    round, driver, team, grid, rel_pace). Recent pace uses earlier races only."""
    t = history[history["rel_pace"].abs() <= PACE_CLIP].copy()
    t["ri"] = t["year"] * 100 + t["round"]
    t = t.sort_values("ri")

    def prev(g: pd.Series) -> pd.Series:
        return g.shift(1).ewm(halflife=HALFLIFE, min_periods=1).mean()

    t["drv_recent"] = t.groupby("driver")["rel_pace"].transform(prev)
    team = t.groupby(["team", "ri"])["rel_pace"].mean().rename("tp").reset_index().sort_values("ri")
    team["team_recent"] = team.groupby("team")["tp"].transform(prev)
    t = t.merge(team[["team", "ri", "team_recent"]], on=["team", "ri"], how="left")
    t["g"] = t["grid"].clip(upper=22) - 10.5
    t[["drv_recent", "team_recent"]] = t[["drv_recent", "team_recent"]].fillna(0.0)
    return t


def predict_pace(history: pd.DataFrame, field: pd.DataFrame) -> dict[str, float]:
    """Pace offset (s/lap, relative to the field) for each car in ``field``
    (driver, team, grid), from a regression fitted on ``history`` (earlier
    races only, measured ``rel_pace``)."""
    hist = pace_features(history)
    X = np.c_[np.ones(len(hist)), hist[list(PACE_FEATURES)]]
    coef = np.linalg.lstsq(X, hist["rel_pace"], rcond=None)[0]

    last_drv = hist.groupby("driver")["rel_pace"].apply(
        lambda s: s.ewm(halflife=HALFLIFE).mean().iloc[-1]).to_dict()
    team_race = hist.groupby(["team", "ri"])["rel_pace"].mean().reset_index().sort_values("ri")
    last_team = team_race.groupby("team")["rel_pace"].apply(
        lambda s: s.ewm(halflife=HALFLIFE).mean().iloc[-1]).to_dict()
    out = {}
    for _, row in field.iterrows():
        x = np.array([1.0, min(row["grid"], 22) - 10.5,
                      last_drv.get(row["driver"], 0.0), last_team.get(row["team"], 0.0)])
        out[str(row["driver"])] = float(x @ coef)
    return out


def _jitter(pits: list[int], total: int, rng: np.random.Generator, spread: int = 2) -> list[int]:
    out, low = [], 5
    for p in pits:
        q = int(np.clip(p + rng.integers(-spread, spread + 1), low, total - 5))
        out.append(q)
        low = q + 5
    return out


def forecast_stop_call(
    grid: dict[str, int],
    pace: dict[str, float],
    plans: dict[int, tuple[list[str], list[int]]],
    total_laps: int,
    lap_time: Callable[[str, float, int], float],
    *,
    pit_loss: float,
    sc_model,
    difficulty: float,
    rival_two_stop_share: float,
    params: TrafficParams,
    runs: int = 16,
    seed: int = 0,
) -> dict:
    """The stop count that gains places on average, and by how much."""
    if 1 not in plans or 2 not in plans:
        return {"call": 2 if 2 in plans else 1, "gain_one_stop": None}
    drivers = list(grid)
    gains = []
    for target in drivers:
        diffs = []
        for r in range(runs):
            rng = np.random.default_rng(seed * 10_000 + r)
            states = sc_model.sample_states(total_laps, 1, rng)[0].astype(int)
            states[states > SC] = SC                         # red flag: treat as SC
            rival = {d: (2 if rng.random() < rival_two_stop_share else 1) for d in drivers}
            rival_pits = {d: _jitter(plans[rival[d]][1], total_laps, rng) for d in drivers}
            pos = {}
            for k in (1, 2):
                cars = []
                for d in drivers:
                    if d == target:
                        comps, pits = plans[k]
                    else:
                        comps, pits = plans[rival[d]][0], rival_pits[d]
                    cars.append(Car(d, grid[d], pace[d], list(comps), list(pits)))
                out = simulate_field(cars, total_laps, lap_time, pit_loss=pit_loss, states=states,
                                     difficulty=difficulty, params=params, pace_noise=0.3,
                                     rng=np.random.default_rng(seed * 10_000 + r + 7))
                pos[k] = out[target]["position"]
            diffs.append(pos[2] - pos[1])
        gains.append(float(np.mean(diffs)))
    gain = float(np.mean(gains))                            # >0: one stop finishes higher
    return {"call": 1 if gain > 0 else 2, "gain_one_stop": round(gain, 3),
            "per_driver": dict(zip(drivers, np.round(gains, 3)))}


FUEL_S = 0.03 * 110.0    # s/lap of fuel effect from a full tank to empty


def field_stops(race: pd.DataFrame) -> tuple[int, float]:
    """The stop count most of the field ran, and the share that stopped twice or more."""
    from collections import Counter
    stops = race.groupby("driver", observed=True)["stint"].nunique() - 1
    return int(Counter(stops).most_common(1)[0][0]), float((stops >= 2).mean())


def _shortlist(eng, track: str, season: int, cap: int | None, k: int) -> list[dict]:
    """The engine's ranked plans with exactly ``k`` stops (best first)."""
    try:
        rec = eng.recommend(track, season=season, n_runs=1500, max_stops=k, top_k=64,
                            max_stint_laps=cap)
    except ValueError:
        return []
    return [p for p in rec["shortlist"] if p["n_stops"] == k]


def candidate_plans(eng, track: str, season: int, cap: int | None) -> dict[int, tuple[list[str], list[int]]]:
    """The engine's best one-stop and best two-stop plan for this race."""
    plans = {}
    for k in (1, 2):
        c = _shortlist(eng, track, season, cap, k)
        if c:
            plans[k] = (list(c[0]["compounds"]), list(c[0]["pit_laps"]))
    return plans


def race_context(eng, season: int, track: str, field: pd.DataFrame, past: pd.DataFrame,
                 pace_history: pd.DataFrame, *, cap: int | None = None) -> dict:
    """Everything known before the race that the multi-car calls need."""
    from f1se.models.compound_pace import pooled_offsets, season_offsets

    total = eng.total_laps_by_track[track]
    field = field.copy()
    field["grid"] = pd.to_numeric(field["grid"], errors="coerce").fillna(0).astype(int).replace(0, 22)
    model = eng._model_for(season)
    era = past[past.year >= 2026] if season >= 2026 else past[past.year < 2026]
    offsets = pooled_offsets(season_offsets(era if era["round"].nunique() >= 3 else past))

    def lap_time(comp, age, lap):
        return offsets.get(comp, 0.0) + model.slope(comp, track) * age + FUEL_S * max(total - lap, 0) / total

    prev_here = past[past.event_name == track]
    if len(prev_here):
        last = prev_here[prev_here.year == prev_here.year.max()]
        last = last[last["round"] == last["round"].max()]
        share, last_here = field_stops(last)[1], field_stops(last)[0]
    else:
        latest = past[past.year == past.year.max()]
        share = float(np.mean([field_stops(g)[1] for _, g in latest.groupby("round")]))
        last_here = None
    return {"eng": eng, "season": season, "track": track, "cap": cap, "total": total,
            "grid": dict(zip(field.driver, field.grid)), "pace": predict_pace(pace_history, field),
            "plans": candidate_plans(eng, track, season, cap), "lap_time": lap_time,
            "pit_loss": eng._pit_loss(track), "sc_model": eng._sc_model(track, season=season),
            "difficulty": eng.overtaking.difficulty.get(track, eng.overtaking.default_difficulty),
            "share": share, "last_here": last_here}


def forecast_race(eng, season: int, track: str, field: pd.DataFrame, past: pd.DataFrame,
                  pace_history: pd.DataFrame, params: TrafficParams, *, cap: int | None = None,
                  seed: int = 0, runs: int = 16, ctx: dict | None = None) -> dict:
    """The pre-race stop-count call for one race, from what is known before it.

    ``field`` is the starting grid (driver, team, grid); ``past`` the dry laps of
    races before this one; ``pace_history`` measured race pace of races before
    this one. The engine must hold this track's total laps. Used by both the
    walk-forward backtest and the pre-registration bot, so the call that gets
    locked is the one that was tested.
    """
    c = ctx or race_context(eng, season, track, field, past, pace_history, cap=cap)
    fc = forecast_stop_call(c["grid"], c["pace"], c["plans"], c["total"], c["lap_time"],
                            pit_loss=c["pit_loss"], sc_model=c["sc_model"], difficulty=c["difficulty"],
                            rival_two_stop_share=c["share"], params=params, runs=runs, seed=seed)
    comps, pits = c["plans"].get(fc["call"], ([], []))
    return {**fc, "compounds": list(comps), "pit_laps": list(pits),
            "rival_share_2stop": round(c["share"], 2), "last_here": c["last_here"]}


def shift_plan(pits: list[int], first: float, total: int, min_stint: int = 5) -> list[int]:
    """``pits`` moved so the first stop falls on ``first``, spacing kept, within the race."""
    delta = int(round(first)) - pits[0]
    out, low = [], min_stint
    for p in pits:
        q = int(np.clip(p + delta, low, total - min_stint))
        out.append(q)
        low = q + min_stint
    return out


def anchored_plan(ctx: dict, k: int, first_stop: float) -> tuple[list[str], list[int]] | None:
    """The engine's ``k``-stop plan whose first stop is nearest ``first_stop``
    (ties to the engine's ranking), from its ranked shortlist (METHODOLOGY §32).

    The field's history decides *when*; the engine still decides the tyres for
    that timing, and every candidate already obeys tyre-life limits and any
    official stint cap. Moving a plan's stops instead (``shift_plan``) can
    leave a soft tyre for 40 laps.
    """
    cands = _shortlist(ctx["eng"], ctx["track"], ctx["season"], ctx["cap"], k)
    if not cands:
        return None
    best = min(range(len(cands)), key=lambda i: (abs(cands[i]["pit_laps"][0] - first_stop), i))
    return list(cands[best]["compounds"]), list(cands[best]["pit_laps"])


def choose_pit_plan(ctx: dict, k: int, rival_first_stop: float, params: TrafficParams, *,
                    runs: int = 16, seed: int = 0) -> dict:
    """The ``k``-stop plan that finishes highest on average (METHODOLOGY §32).

    Candidates: the engine's ``k``-stop shortlist, the best plan for each
    first-stop lap. Rivals one- or two-stop in the field's share here, on the
    engine's plan moved so they first stop when the field usually does at this
    circuit (``rival_first_stop``), jittered. Every driver on the grid takes a
    turn as the car being planned for, on every candidate, under the same
    sampled safety cars and rival choices (common random numbers).
    """
    plans, total, drivers = ctx["plans"], ctx["total"], list(ctx["grid"])
    cands, seen = [], set()
    for p in _shortlist(ctx["eng"], ctx["track"], ctx["season"], ctx["cap"], k):
        if p["pit_laps"][0] not in seen:
            seen.add(p["pit_laps"][0])
            cands.append((list(p["compounds"]), list(p["pit_laps"])))
    if not cands or not plans:
        return {"compounds": [], "pit_laps": [], "scores": {}}
    rival_base = {n: (pl[0], shift_plan(pl[1], rival_first_stop, total)) for n, pl in plans.items()}
    pos = np.zeros(len(cands))
    for r in range(runs):
        rng = np.random.default_rng(seed * 10_000 + r)
        states = ctx["sc_model"].sample_states(total, 1, rng)[0].astype(int)
        states[states > SC] = SC
        rival = {d: (2 if 2 in rival_base and rng.random() < ctx["share"] else min(rival_base))
                 for d in drivers}
        rival_pits = {d: _jitter(rival_base[rival[d]][1], total, rng) for d in drivers}
        for target in drivers:
            for i, (comps, pits) in enumerate(cands):
                cars = [Car(d, ctx["grid"][d], ctx["pace"][d], list(comps), list(pits)) if d == target
                        else Car(d, ctx["grid"][d], ctx["pace"][d], list(rival_base[rival[d]][0]),
                                 list(rival_pits[d]))
                        for d in drivers]
                out = simulate_field(cars, total, ctx["lap_time"], pit_loss=ctx["pit_loss"], states=states,
                                     difficulty=ctx["difficulty"], params=params, pace_noise=0.3,
                                     rng=np.random.default_rng(seed * 10_000 + r + 7))
                pos[i] += out[target]["position"]
    pos /= runs * len(drivers)
    best = int(np.argmin(pos))
    return {"compounds": cands[best][0], "pit_laps": cands[best][1],
            "scores": {"-".join(map(str, c[1])): round(float(v), 3) for c, v in zip(cands, pos)}}
