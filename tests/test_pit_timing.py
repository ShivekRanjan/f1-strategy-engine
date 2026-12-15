"""Pit timing from the field's history, and moving a plan's stops (METHODOLOGY §31-32)."""
import pandas as pd

from f1se.models.pit_timing import first_stop_table, history_first_stop
from f1se.sim.multicar_forecast import shift_plan


def _race(year, rnd, track, total, first_pits, status="1"):
    rows = []
    for i, p in enumerate(first_pits):
        for lap in range(1, total + 1):
            rows.append({"year": year, "round": rnd, "event_name": track, "driver": f"D{i}",
                         "lap_number": lap, "is_pit_in_lap": lap == p,
                         "track_status": status if lap == p else "1"})
    return pd.DataFrame(rows)


def _dry(year, rnd, track, n_drivers, stints):
    return pd.DataFrame([{"year": year, "round": rnd, "event_name": track, "driver": f"D{i}", "stint": s}
                         for i in range(n_drivers) for s in range(1, stints + 1)])


def test_first_stop_table_skips_damage_stops_and_flags_safety_car_stops():
    rl = pd.concat([_race(2025, 1, "X", 50, [1, 20, 20, 22]),          # lap 1 = damage stop, ignored
                    _race(2025, 2, "Y", 50, [10, 10, 30], status="4")])  # all under SC
    dry = pd.concat([_dry(2025, 1, "X", 4, 2), _dry(2025, 2, "Y", 3, 1)])
    t = first_stop_table(rl, dry).set_index("round")
    assert t.loc[1, "first_all"] == 20 and t.loc[1, "share"] == 20 / 50
    assert t.loc[2, "first_all"] == 10 and pd.isna(t.loc[2, "first_green"])
    assert bool(t.loc[1, "dry"]) and not bool(t.loc[2, "dry"])     # race 2: nobody stopped in the dry


def test_history_uses_dry_editions_here_else_every_dry_race():
    t = pd.DataFrame({"year": [2024, 2025, 2025, 2026], "round": [3, 3, 5, 1],
                      "event_name": ["X", "X", "Z", "X"], "dry": [True, False, True, True],
                      "share": [0.30, 0.90, 0.50, 0.10]})
    assert history_first_stop(t, 2026, 2, "X", 60) == 12.0       # median(0.30, 0.10): the wet 2025 is skipped
    assert history_first_stop(t, 2026, 1, "X", 60) == 18.0       # only races before this one
    assert history_first_stop(t, 2026, 2, "New", 50) == 15.0     # no history here: median of all dry (0.3,0.5,0.1)


def test_shift_plan_keeps_spacing_and_stays_in_the_race():
    assert shift_plan([41], 15, 58) == [15]
    assert shift_plan([20, 41], 14, 66) == [14, 35]
    assert shift_plan([40, 55], 50, 60) == [50, 55]               # second stop clipped, still 5 laps apart


def test_anchored_plan_takes_the_engines_plan_nearest_the_usual_stop():
    from f1se.sim.multicar_forecast import anchored_plan

    class Eng:   # the engine's ranked shortlist, best first
        def recommend(self, track, **kw):
            return {"shortlist": [
                {"n_stops": 1, "compounds": ("HARD", "SOFT"), "pit_laps": (41,)},
                {"n_stops": 1, "compounds": ("MEDIUM", "HARD"), "pit_laps": (17,)},
                {"n_stops": 1, "compounds": ("SOFT", "HARD"), "pit_laps": (14,)},
                {"n_stops": 1, "compounds": ("HARD", "MEDIUM"), "pit_laps": (14,)},
                {"n_stops": 2, "compounds": ("SOFT", "MEDIUM", "HARD"), "pit_laps": (15, 35)}]}
    ctx = {"eng": Eng(), "track": "X", "season": 2026, "cap": None}
    assert anchored_plan(ctx, 1, 15.7) == (["MEDIUM", "HARD"], [17])   # nearest first stop
    assert anchored_plan(ctx, 1, 14.0) == (["SOFT", "HARD"], [14])     # tie: the engine's ranking
    assert anchored_plan(ctx, 2, 30) == (["SOFT", "MEDIUM", "HARD"], [15, 35])
