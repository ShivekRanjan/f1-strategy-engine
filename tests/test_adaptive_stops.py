"""Pitting under a safety car (METHODOLOGY §35)."""
import numpy as np

from f1se.sim.adaptive import adaptive_totals, realised_pit_laps
from f1se.sim.simulate import Strategy, green_and_pit, race_totals


def pace(c, age, lap):
    return {"SOFT": 0.0, "MEDIUM": 0.3, "HARD": 0.6}[c] + 0.05 * age


PLAN = Strategy(("MEDIUM", "HARD"), (30,))
KW = dict(pit_loss_s=22.0, pit_loss_sc_s=11.0)


def states(total, runs, sc_laps):
    s = np.zeros((runs, total), dtype=np.int8)
    for lap in sc_laps:
        s[:, lap - 1] = 2
    return s


def test_no_safety_car_keeps_the_planned_lap_and_the_same_time():
    s = states(55, 4, [])
    assert (realised_pit_laps(PLAN, 55, pace, s, **KW) == 30).all()
    noise = np.zeros((4, 55))
    g, m = green_and_pit(PLAN, 55, pace)
    fixed = race_totals(g, m, s, noise, **KW)
    adapt, _ = adaptive_totals(PLAN, 55, pace, s, noise, **KW)
    assert np.allclose(adapt, fixed)


def test_a_safety_car_near_the_stop_brings_it_forward_and_saves_time():
    s = states(55, 2, [28, 29])
    pits = realised_pit_laps(PLAN, 55, pace, s, **KW)
    assert (pits[:, 0] == 28).all()
    noise = np.zeros((2, 55))
    g, m = green_and_pit(PLAN, 55, pace)
    adapt, _ = adaptive_totals(PLAN, 55, pace, s, noise, **KW)
    assert (adapt < race_totals(g, m, s, noise, **KW)).all()


def test_too_early_or_too_short_a_stint_is_ignored():
    early = states(55, 1, [5])                       # under the 8-lap minimum stint
    assert realised_pit_laps(PLAN, 55, pace, early, **KW)[0, 0] == 30
    # a stint-length cap the longer final stint would break
    s = states(55, 1, [12])
    assert realised_pit_laps(PLAN, 55, pace, s, max_stint={"HARD": 30}, **KW)[0, 0] == 30


def test_only_worth_it_when_the_saving_beats_the_tyre_cost():
    # a 1 s/lap wear rate on the hard makes a much longer final stint dearer than the pit saving
    def steep(c, age, lap):
        return 1.0 * age if c == "HARD" else 0.0
    s = states(55, 1, [10])
    assert realised_pit_laps(PLAN, 55, steep, s, **KW)[0, 0] == 30


def test_outside_the_window_the_plan_is_kept():
    s = states(55, 1, [24])                          # 6 laps early: real teams mostly stay out
    assert realised_pit_laps(PLAN, 55, pace, s, **KW)[0, 0] == 30
    assert realised_pit_laps(PLAN, 55, pace, s, window=None, **KW)[0, 0] == 24


def test_pit_now_margin_follows_tyre_wear_and_the_discount():
    from f1se.sim.inrace import RaceState, pit_now_margin
    from f1se.sim.safety_car import SafetyCarModel

    sc = SafetyCarModel(prob_per_lap=0.0, mean_duration=3, vsc_mean_duration=2)
    worn = RaceState(55, 30, "MEDIUM", 30, ("MEDIUM",), stints_used=("MEDIUM",))
    fresh = RaceState(55, 30, "HARD", 3, ("MEDIUM", "HARD"), stints_used=("MEDIUM", "HARD"))
    kw = dict(sc_model=sc, pit_loss_s=22.0, pit_loss_sc_s=11.0, n_runs=200, max_future_stops=1)

    def same(c, age, lap):                       # compounds equal: only tyre age matters
        return 0.05 * age
    m_worn = pit_now_margin(worn, same, neutral=2, **kw)
    m_fresh = pit_now_margin(fresh, same, neutral=2, **kw)
    assert m_worn["margin_s"] > 0 and m_worn["p_pit_now_quicker"] > 0.5     # one stop owed, cheap now
    assert m_fresh["margin_s"] < 0                                            # done stopping: stay out
    assert m_worn["discount_s"] == 11.0
    assert pit_now_margin(worn, same, neutral=1, **kw)["discount_s"] < 11.0   # a VSC discounts less
