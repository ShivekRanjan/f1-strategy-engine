"""Pre-race multi-car forecast (sim/multicar_forecast.py)."""

import pandas as pd

from f1se.sim.multicar import TrafficParams
from f1se.sim.multicar_forecast import forecast_stop_call, predict_pace
from f1se.sim.safety_car import SafetyCarModel


def _history():
    rows = []
    for rnd in range(1, 9):
        for i, (drv, team) in enumerate([("A", "T1"), ("B", "T1"), ("C", "T2"), ("D", "T2")]):
            rows.append({"year": 2025, "round": rnd, "driver": drv, "team": team,
                         "grid": i + 1, "rel_pace": 0.2 * i - 0.3})
    return pd.DataFrame(rows)


def test_predicted_pace_follows_grid_and_form():
    field = pd.DataFrame({"driver": ["A", "D"], "team": ["T1", "T2"], "grid": [1, 4]})
    pace = predict_pace(_history(), field)
    assert pace["A"] < pace["D"]


def _call(pit_loss, slope):
    grid = {d: i + 1 for i, d in enumerate("ABCDEF")}
    pace = dict.fromkeys(grid, 0.0)
    plans = {1: (["MEDIUM", "HARD"], [25]), 2: (["MEDIUM", "HARD", "MEDIUM"], [17, 34])}
    return forecast_stop_call(grid, pace, plans, 50, lambda c, a, lap: 90.0 + slope * a,
                              pit_loss=pit_loss, sc_model=SafetyCarModel(prob_per_lap=0.0),
                              difficulty=0.5, rival_two_stop_share=0.5, params=TrafficParams(), runs=4)


def test_expensive_stops_and_gentle_tyres_mean_one_stop():
    assert _call(pit_loss=40.0, slope=0.01)["call"] == 1


def test_savage_tyre_wear_means_two_stops():
    assert _call(pit_loss=10.0, slope=0.6)["call"] == 2
