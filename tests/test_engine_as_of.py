"""An engine built as of a race must not contain that race or anything later."""

import pytest

from f1se.config import PROJECT_ROOT
from f1se.engine import StrategyEngine

PROC = PROJECT_ROOT / "data" / "processed"


@pytest.mark.skipif(not (PROC / "dry_laps.parquet").exists(), reason="needs processed data")
def test_as_of_build_sees_only_earlier_races():
    early = StrategyEngine.from_processed(as_of=(2026, 1))
    later = StrategyEngine.from_processed(as_of=(2026, 5))

    races = later.laps[["year", "round"]].drop_duplicates()
    assert not ((races.year == 2026) & (races["round"] >= 5)).any()
    assert ((races.year == 2026) & (races["round"] == 4)).any()
    assert not (early.laps["year"] >= 2026).any()

    # calibrations are refitted from what each build could see
    assert early.vsc_scale_2026 == 1.0          # no 2026 VSCs yet
    assert later.vsc_scale_2026 != 1.0
    assert early.pit_loss_by_track != later.pit_loss_by_track
