"""Team names must not depend on which source answered a pull.

December 2026: the weekly refresh (GitHub can't reach F1's timing feed, so
FastF1 fell back to Ergast) re-pulled 2026 as "Red Bull", "RB F1 Team",
"Alpine F1 Team", and team form reset for three teams.
"""
import pandas as pd

from f1se.config import PROJECT_ROOT
from f1se.data.teams import canonical_team, canonical_teams


def test_ergast_names_map_to_the_timing_feed_names_of_that_season():
    assert canonical_team("Red Bull", 2026) == "Red Bull Racing"
    assert canonical_team("Alpine F1 Team", 2026) == "Alpine"
    assert canonical_team("Cadillac F1 Team", 2026) == "Cadillac"
    assert canonical_team("RB F1 Team", 2024) == "RB"
    assert canonical_team("RB F1 Team", 2025) == "Racing Bulls"
    assert canonical_team("Sauber", 2025) == "Kick Sauber"
    assert canonical_team("Ferrari", 2026) == "Ferrari"
    df = pd.DataFrame({"year": [2024, 2026], "team": ["RB F1 Team", "Red Bull"]})
    assert canonical_teams(df)["team"].tolist() == ["RB", "Red Bull Racing"]


def test_results_and_lap_data_agree_on_every_drivers_team():
    proc = PROJECT_ROOT / "data" / "processed"
    res = pd.read_parquet(proc / "results.parquet")
    laps = pd.read_parquet(proc / "dry_laps.parquet", columns=["year", "round", "driver", "team"])
    lt = laps.groupby(["year", "round", "driver"], observed=True)["team"].first().reset_index()
    m = res.merge(lt, on=["year", "round", "driver"], suffixes=("_res", "_laps"))
    bad = m[m["team_res"].astype(str) != m["team_laps"].astype(str)]
    assert bad.empty, bad[["year", "round", "driver", "team_res", "team_laps"]].head().to_string()
