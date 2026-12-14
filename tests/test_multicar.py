"""Behaviour of the multi-car simulator (sim/multicar.py)."""

import numpy as np

from f1se.sim.multicar import SC, Car, TrafficParams, pass_probability, simulate_field


def flat(comp, age, lap):
    return 90.0


def _cars(**offsets):
    return [Car(d, i + 1, off, ["MEDIUM"], []) for i, (d, off) in enumerate(offsets.items())]


def test_much_faster_car_gets_past():
    out = simulate_field(_cars(SLOW=1.5, FAST=0.0), 30, flat, pit_loss=20.0, difficulty=0.5,
                         rng=np.random.default_rng(0))
    assert out["FAST"]["position"] == 1


def test_marginally_faster_car_is_held_on_a_hard_track():
    out = simulate_field(_cars(SLOW=0.1, FAST=0.0), 30, flat, pit_loss=20.0, difficulty=1.0,
                         rng=np.random.default_rng(0))
    assert out["SLOW"]["position"] == 1
    free = simulate_field(_cars(SLOW=0.1, FAST=0.0), 30, flat, pit_loss=20.0,
                          params=TrafficParams.free_air())
    assert free["FAST"]["position"] == 1          # in free air pace alone decides


def test_a_stop_costs_places():
    cars = [Car("A", 1, 0.0, ["MEDIUM", "HARD"], [15]), Car("B", 2, 0.05, ["MEDIUM"], []),
            Car("C", 3, 0.10, ["MEDIUM"], [])]
    out = simulate_field(cars, 30, flat, pit_loss=20.0, params=TrafficParams.free_air())
    assert out["A"]["position"] == 3


def test_safety_car_bunches_the_field():
    states = np.zeros(20, dtype=int)
    states[10:14] = SC
    cars = _cars(A=0.0, B=1.0)
    simulate_field(cars, 14, flat, pit_loss=20.0, states=states)
    assert abs(cars[1].cum - cars[0].cum) <= TrafficParams().sc_gap + 1e-9


def test_retired_car_has_no_position():
    cars = _cars(A=0.0, B=0.5)
    cars[0].retire_lap = 5
    out = simulate_field(cars, 20, flat, pit_loss=20.0)
    assert out["A"]["position"] is None and out["B"]["position"] == 1


def test_pass_probability_rises_with_advantage_and_falls_with_difficulty():
    p = TrafficParams()
    assert pass_probability(1.0, 0.5, p) > pass_probability(0.3, 0.5, p)
    assert pass_probability(0.6, 0.0, p) > pass_probability(0.6, 1.0, p)
