"""No feature used to predict a race may depend on that race's own result.

An external review (December 2026) found team form lagged by row rather than by
race, so a team's second driver saw the first driver's same-race points. This
test perturbs one race's results and requires every feature for that race to
stay put.
"""

import pandas as pd

from f1se.standalone.podium import FEATURE_COLS, build_features


def _results():
    rows = []
    for rnd in range(1, 9):
        for i, (drv, team) in enumerate([("A", "T1"), ("B", "T1"), ("C", "T2"), ("D", "T2")]):
            pos = (i + rnd) % 4 + 1
            rows.append({"year": 2026, "round": rnd, "event_name": f"R{rnd}", "driver": drv, "team": team,
                         "grid": pos, "position": pos, "points": [25, 18, 15, 12][pos - 1], "status": "Finished"})
    return pd.DataFrame(rows)


def test_a_race_result_never_moves_its_own_features():
    res = _results()
    pert = res.copy()
    m = pert["round"] == 6
    pert.loc[m, "points"] += 100
    pert.loc[m, "position"] = pert.loc[m, "position"][::-1].to_numpy()
    k = ["year", "round", "driver"]
    a = build_features(res).set_index(k).sort_index()
    b = build_features(pert).set_index(k).sort_index()
    r6 = a.index.get_level_values("round") == 6
    cols = [c for c in FEATURE_COLS if c != "grid"]
    pd.testing.assert_frame_equal(a.loc[r6, cols], b.loc[r6, cols])
    # ...while the next race does see it, or the test would pass vacuously.
    r7 = a.index.get_level_values("round") == 7
    assert not a.loc[r7, "team_form_pts"].equals(b.loc[r7, "team_form_pts"])


def test_teammates_share_one_team_form_value():
    f = build_features(_results())
    per = f.groupby(["round", "team"])["team_form_pts"].nunique()
    assert (per == 1).all()
