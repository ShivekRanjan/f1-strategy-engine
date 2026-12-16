"""Pit under a safety car: the stop a plan takes when the race hands it a cheap one.

The simulator used to race every plan on its fixed pit laps. A stop taken under
a safety car or VSC was priced cheaper, but only when a plan's fixed lap happened
to fall under one, so the engine never valued being able to react the way
teams do (METHODOLOGY §35).

The policy: on a neutralised lap, a car whose next
planned stop is still ahead pits now if the cheaper stop saves more than the
change in tyre time costs (a shorter stint now and a longer one after, priced
by the engine's own pace model). Minimum stint length and any stint-length cap
are respected, and later stops stay on their planned laps. Its one setting,
how close to the plan a stop must be (``SC_STOP_WINDOW``), is set so the share
of stops taken under a safety car matches the real field's. It only ever brings
a stop forward: deciding to wait for a safety car that might come needs
foresight a team doesn't have.
"""
from __future__ import annotations

import numpy as np

from f1se.sim.safety_car import RED_PIT_LOSS_S, VSC_PIT_LOSS_FRACTION
from f1se.sim.simulate import PaceFn, Strategy, green_and_pit, race_totals

# Real teams take a safety-car stop only when it falls close to their plan: a
# 2-lap window makes 10.5% of the engine's first stops fall under a SC/VSC
# against 10.7% for the field (2024-25; analysis/adaptive_stops_backtest.py).
# Without one the policy pits under 29%: on its own clock every cheap stop pays,
# but most of the field pits too, so the gain over rivals is small.
SC_STOP_WINDOW = 2


def _states(sc_mask: np.ndarray) -> np.ndarray:
    return sc_mask.astype(np.int8) * 2 if sc_mask.dtype == bool else sc_mask


def _moved(strategy: Strategy, k: int, lap: int) -> Strategy:
    pits = list(strategy.pit_laps)
    pits[k] = lap
    return Strategy(compounds=strategy.compounds, pit_laps=tuple(pits))


def realised_pit_laps(
    strategy: Strategy,
    total_laps: int,
    pace_fn: PaceFn,
    sc_mask: np.ndarray,
    *,
    pit_loss_s: float,
    pit_loss_sc_s: float,
    min_stint: int = 8,
    max_stint: dict[str, int] | None = None,
    start_age: dict | None = None,
    green_total=None,
    window: int | None = SC_STOP_WINDOW,
) -> np.ndarray:
    """``(runs, n_stops)`` pit laps each sampled race actually takes.

    ``window``: a stop is only brought forward if it was planned at most this
    many laps later (``None``: any distance).
    """
    states = _states(sc_mask)
    runs = states.shape[0]
    planned = np.array(strategy.pit_laps, dtype=int)
    out = np.tile(planned, (runs, 1))
    if not len(planned):
        return out
    if green_total is None:
        def green_total(s):
            return float(green_and_pit(s, total_laps, pace_fn, start_age)[0].sum())
    base = green_total(strategy)
    price_of_state = np.array([pit_loss_s, pit_loss_s * VSC_PIT_LOSS_FRACTION, pit_loss_sc_s, RED_PIT_LOSS_S])
    for k, p in enumerate(planned):
        lo_planned = (planned[k - 1] if k else 0) + min_stint
        nxt = planned[k + 1] if k + 1 < len(planned) else total_laps
        cap = (max_stint or {}).get(strategy.compounds[k + 1])
        gain = np.full(total_laps + 1, -np.inf)          # index = in-lap
        for q in range(max(lo_planned, 1, p - window if window is not None else 1), p):
            if cap is not None and nxt - q > cap:
                continue
            gain[q] = -(green_total(_moved(strategy, k, q)) - base)   # tyre time saved (usually negative)
        prev = out[:, k - 1] if k else np.zeros(runs, dtype=int)
        laps = np.arange(1, total_laps + 1)
        ok = (laps[None, :] < p) & (laps[None, :] >= (prev + min_stint)[:, None]) & np.isfinite(gain[1:])[None, :]
        saving = pit_loss_s - price_of_state[np.clip(states, 0, 3)] + gain[1:][None, :]
        take = ok & (states > 0) & (saving > 0)
        hit = take.any(axis=1)
        out[hit, k] = take[hit].argmax(axis=1) + 1
    return out


def adaptive_totals(
    strategy: Strategy,
    total_laps: int,
    pace_fn: PaceFn,
    sc_mask: np.ndarray,
    noise: np.ndarray,
    *,
    pit_loss_s: float,
    pit_loss_sc_s: float,
    sc_lap_factor: float = 1.4,
    min_stint: int = 8,
    max_stint: dict[str, int] | None = None,
    start_age: dict | None = None,
    start_effect: dict | None = None,
    wear: np.ndarray | None = None,
    cache: dict | None = None,
    window: int | None = SC_STOP_WINDOW,
) -> tuple[np.ndarray, np.ndarray]:
    """Race totals with the pit-under-a-safety-car policy, and the laps it pitted.

    ``cache`` (shared across plans) holds each realised plan's green lap times.
    ``wear`` is the ``(runs, 3)`` sampled wear-rate error from
    :func:`f1se.sim.optimize.wear_draws`.
    """
    from f1se.sim.optimize import age_exposure

    cache = {} if cache is None else cache

    def green(s: Strategy):
        key = (s.compounds, s.pit_laps)
        if key not in cache:
            cache[key] = green_and_pit(s, total_laps, pace_fn, start_age, start_effect)
        return cache[key]

    def green_total(s: Strategy) -> float:
        return float(green(s)[0].sum())

    pits = realised_pit_laps(strategy, total_laps, pace_fn, sc_mask, pit_loss_s=pit_loss_s,
                             pit_loss_sc_s=pit_loss_sc_s, min_stint=min_stint, max_stint=max_stint,
                             start_age=start_age, green_total=green_total, window=window)
    totals = np.empty(sc_mask.shape[0])
    uniq, inverse = np.unique(pits, axis=0, return_inverse=True)
    for i, row in enumerate(uniq):
        idx = np.flatnonzero(inverse.ravel() == i)
        s = Strategy(compounds=strategy.compounds, pit_laps=tuple(int(x) for x in row))
        g, m = green(s)
        t = race_totals(g, m, sc_mask[idx], noise[idx], pit_loss_s=pit_loss_s,
                        pit_loss_sc_s=pit_loss_sc_s, sc_lap_factor=sc_lap_factor)
        if wear is not None:
            t = t + wear[idx] @ age_exposure(s, total_laps, start_age)
        totals[idx] = t
    return totals, pits
