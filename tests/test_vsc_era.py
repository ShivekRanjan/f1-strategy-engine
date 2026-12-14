"""Current-era VSC scaling, and sensitivity scaling that keeps every state."""

import pandas as pd

from f1se.engine import StrategyEngine
from f1se.sim.safety_car import SafetyCarModel, vsc_era_ratio


def _status(year, rnd, laps, vsc_laps):
    return pd.DataFrame({"year": year, "round": rnd, "event_name": "T", "driver": "X",
                         "lap_number": range(1, laps + 1),
                         "track_status": ["6" if i in vsc_laps else "1" for i in range(1, laps + 1)]})


def test_ratio_compares_the_era_to_the_pool():
    old = pd.concat([_status(2025, r, 50, {10}) for r in (1, 2, 3)])       # 3 VSCs / 150 laps
    new = pd.concat([_status(2026, r, 50, {10, 30}) for r in (1,)])        # 2 VSCs / 50 laps
    s = pd.concat([old, new])
    assert abs(vsc_era_ratio(s, 2026) - (2 / 50) / (5 / 200)) < 1e-9
    assert vsc_era_ratio(old, 2026) == 1.0


def test_scaling_keeps_vsc_and_red_and_applies_only_to_the_era():
    sc = SafetyCarModel(prob_per_lap=0.01, vsc_prob_per_lap=0.01, red_prob_per_lap=0.002)
    eng = StrategyEngine(deg_model=None, total_laps_by_track={}, sc_models={"T": sc}, vsc_scale_2026=2.0)
    assert eng._sc_model("T", season=2025) is sc
    m = eng._sc_model("T", season=2026)
    assert m.vsc_prob_per_lap == 0.02 and m.prob_per_lap == 0.01
    half = eng._sc_model("T", 0.5, 2025)
    assert (half.prob_per_lap, half.vsc_prob_per_lap, half.red_prob_per_lap) == (0.005, 0.005, 0.001)
