"""The starting tyre's lap-1 effect and the safety-car timing profile (METHODOLOGY §33)."""
import numpy as np

from f1se.sim.optimize import Strategy
from f1se.sim.safety_car import SafetyCarModel
from f1se.sim.simulate import green_and_pit


def pace(c, age, lap):
    return {"SOFT": 0.0, "MEDIUM": 0.0, "HARD": 0.0}[c] + 0.05 * age


def test_mirror_plans_tie_without_the_start_effect_and_split_with_it():
    """The engine's blind spot: stint order didn't matter."""
    soft_first = Strategy(compounds=("SOFT", "HARD"), pit_laps=(20,))
    hard_first = Strategy(compounds=("HARD", "SOFT"), pit_laps=(38,))
    a, _ = green_and_pit(soft_first, 58, pace)
    b, _ = green_and_pit(hard_first, 58, pace)
    assert abs(a.sum() - b.sum()) < 1e-9
    eff = {"SOFT": -0.3, "MEDIUM": 0.0, "HARD": 0.3}
    a2, _ = green_and_pit(soft_first, 58, pace, start_effect=eff)
    b2, _ = green_and_pit(hard_first, 58, pace, start_effect=eff)
    assert np.isclose(a2.sum() - a.sum(), -0.3) and np.isclose(b2.sum() - b.sum(), 0.3)
    assert a2[1:].tolist() == a[1:].tolist()                 # only lap 1 changes


def test_phase_profile_moves_safety_cars_early_without_changing_how_many():
    flat = SafetyCarModel(prob_per_lap=0.02, mean_duration=1)
    early = SafetyCarModel(prob_per_lap=0.02, mean_duration=1, phase_profile=(2.0, 1.0, 0.6, 0.4))
    runs, laps = 20_000, 60
    f = flat.sample_states(laps, runs, np.random.default_rng(0)) > 0
    e = early.sample_states(laps, runs, np.random.default_rng(0)) > 0
    assert abs(e.sum() / f.sum() - 1) < 0.05                  # same expected count
    assert e[:, :15].mean() > 1.7 * f[:, :15].mean()          # first quarter ~2x
    assert e[:, 45:].mean() < 0.5 * f[:, 45:].mean()          # last quarter ~0.4x
