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
