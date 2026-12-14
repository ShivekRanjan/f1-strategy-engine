"""Multi-car race simulator: strategy with traffic (METHODOLOGY §28).

The original simulator (``simulate.py``) runs one car in free air, so a stop
only costs pit-lane time. In a real race a stop also costs *places*: the car
rejoins behind others and has to pass them again. This simulates the whole
field lap by lap, with the gap to the car ahead as the interaction:

* every car laps at its own pace (shared tyre/fuel model plus a car offset);
* a car that would arrive within ``min_gap`` of the car ahead is held behind it
  unless it passes, with a pass probability that rises with its pace advantage
  and falls with the track's overtaking difficulty;
* running in dirty air (within ``dirty_air_window`` s) costs ``dirty_air_s`` a lap;
* a pit stop adds the track's pit loss, and the car rejoins wherever its time
  puts it;
* under a safety car nobody passes and the field closes up to ``sc_gap``;
  under a VSC nobody passes and gaps hold.

It is a deliberately simple first version: no fuel-saving, no team orders,
cars race their given plans. Its traffic settings are fitted on 2023-25 race
replays and judged on 2026 (``analysis/multicar_replay.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

GREEN, VSC, SC = 0, 1, 2


@dataclass(frozen=True)
class TrafficParams:
    min_gap: float = 0.4           # s: closest a car can follow at the line without passing
    pass_threshold: float = 0.6    # s/lap advantage giving a 50% pass chance on an average track
    pass_scale: float = 0.25       # s: how quickly the pass chance rises with advantage
    dirty_air_s: float = 0.15      # s/lap lost running close behind another car
    dirty_air_window: float = 1.0  # s: how close counts as close
    sc_gap: float = 0.8            # s: spacing of the queue behind a safety car
    sc_factor: float = 1.4         # SC lap = green lap x this
    vsc_factor: float = 1.3        # VSC lap = green lap x this
    start_spacing: float = 0.25    # s between grid slots after the first lap

    @classmethod
    def free_air(cls) -> TrafficParams:
        """No interaction at all: the old single-car assumption, for comparison."""
        return cls(min_gap=0.0, pass_threshold=-1e9, dirty_air_s=0.0, sc_gap=0.0)


@dataclass
class Car:
    driver: str
    grid: int
    pace_offset: float                       # s/lap vs the shared pace model
    compounds: list[str]
    pit_laps: list[int]
    retire_lap: int | None = None
    # filled by the simulation
    cum: float = 0.0
    finished: bool = field(default=True, init=False)


def pass_probability(advantage: float, difficulty: float, p: TrafficParams) -> float:
    """Chance a car with ``advantage`` s/lap gets past this lap. Harder tracks
    (difficulty 0..1) double the advantage needed at the extreme."""
    threshold = p.pass_threshold * (0.5 + difficulty)
    return float(1.0 / (1.0 + np.exp(-(advantage - threshold) / p.pass_scale)))


def simulate_field(
    cars: list[Car],
    total_laps: int,
    lap_time: Callable[[str, float, int], float],
    *,
    pit_loss: float,
    states: np.ndarray | None = None,
    difficulty: float = 0.5,
    params: TrafficParams = TrafficParams(),
    pace_noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, dict]:
    """Race the field once. Returns ``{driver: {"position", "time", "finished"}}``.

    ``lap_time(compound, tyre_age, lap)`` is the shared green-flag pace (tyres
    + fuel), the same function the single-car engine uses. ``states`` is one
    of GREEN/VSC/SC per lap (actual track status in a replay, sampled in a
    forecast). ``pace_noise`` > 0 needs ``rng``.
    """
    states = np.zeros(total_laps, dtype=int) if states is None else states
    rng = rng or np.random.default_rng(0)
    for c in cars:
        c.cum = params.start_spacing * (c.grid - 1)
        c.finished = True
    stint = {c.driver: 0 for c in cars}
    age = {c.driver: 0.0 for c in cars}
    running = [c for c in cars]

    for lap in range(1, total_laps + 1):
        state = int(states[lap - 1]) if lap - 1 < len(states) else GREEN
        order = sorted(running, key=lambda c: c.cum)
        arrivals: dict[str, float] = {}
        prev_car: Car | None = None
        prev_arrival = -np.inf
        for c in order:
            age[c.driver] += 1.0
            comp = c.compounds[min(stint[c.driver], len(c.compounds) - 1)]
            own = lap_time(comp, age[c.driver], lap) + c.pace_offset
            if pace_noise:
                own += rng.normal(0.0, pace_noise)
            pitting = lap in c.pit_laps

            if state == SC:
                # The safety car slows the leader; everyone behind closes up to
                # the queue, so their own lap is only a floor, not the pace.
                if prev_car is None:
                    arrival = c.cum + own * params.sc_factor
                else:
                    arrival = max(c.cum + own, prev_arrival + params.sc_gap)
            elif state == VSC:
                arrival = c.cum + own * params.vsc_factor
            else:
                gap = c.cum - prev_car.cum if prev_car is not None else np.inf
                if gap < params.dirty_air_window:
                    own += params.dirty_air_s
                arrival = c.cum + own
                if prev_car is not None and not pitting and arrival < prev_arrival + params.min_gap:
                    advantage = (prev_arrival - prev_car.cum) - own
                    if rng.random() >= pass_probability(advantage, difficulty, params):
                        arrival = prev_arrival + params.min_gap

            if pitting:
                loss = pit_loss * {GREEN: 1.0, VSC: 0.6, SC: 0.5}[state]
                arrival += loss
                stint[c.driver] += 1
                age[c.driver] = 0.0
            arrivals[c.driver] = arrival
            if not pitting:
                prev_car, prev_arrival = c, arrival

        for c in order:
            c.cum = arrivals[c.driver]
        for c in list(running):
            if c.retire_lap is not None and lap >= c.retire_lap:
                c.finished = False
                running.remove(c)

    finishers = sorted([c for c in cars if c.finished], key=lambda c: c.cum)
    out = {c.driver: {"position": i + 1, "time": c.cum, "finished": True}
           for i, c in enumerate(finishers)}
    for c in cars:
        if not c.finished:
            out[c.driver] = {"position": None, "time": None, "finished": False}
    return out
