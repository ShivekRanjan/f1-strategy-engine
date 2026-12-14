"""Season-wide 2026 backtest — verify every 2026 race against ground truth.

For each 2026 race we hold, checks the model on three fronts the user asked for:
strategy, tyre selection, and pace (degradation). Crucially it's **leave-one-race-
out**: the degradation model that predicts race R is refit *without* R's laps, so
each check is genuinely out-of-sample even though R is now in the dataset.

    .venv\\Scripts\\python.exe analysis/backtest_2026_season.py
"""
from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from f1se.config import PROJECT_ROOT
from f1se.eda import fit_stint_slopes
from f1se.engine import StrategyEngine

PROC = PROJECT_ROOT / "data" / "processed"
COMPS = ["SOFT", "MEDIUM", "HARD"]


def track_temp(year: int, rnd: int) -> float | None:
    """Mean track temperature (°C) for a race, from FastF1 weather (cached)."""
    from f1se.config import enable_cache
    enable_cache()
    import fastf1
    try:
        s = fastf1.get_session(year, int(rnd), "R")
        s.load(laps=False, telemetry=False, weather=True, messages=False)
        w = s.weather_data
        return float(w["TrackTemp"].mean()) if w is not None and len(w) else None
    except Exception:
        return None


def winner_strategy(race_laps: pd.DataFrame, driver: str):
    """Compound sequence + approx pit laps for one driver, from cleaned laps."""
    d = race_laps[race_laps["driver"] == driver].sort_values("lap_number")
    seq, pits = [], []
    for _, g in d.groupby("stint"):
        seq.append(str(g["compound"].iloc[0]))
        pits.append(int(g["lap_number"].max()))
    return seq, pits[:-1]  # drop the final stint's last lap (the flag, not a pit)


# Ablations: switch one component off to measure what it contributes (§27).
VARIANTS = {
    "full": {},
    "no_safety_car": {"sc_scale": 0.0},
    "no_cliff": {"use_cliff": False},
    "no_stop_penalty": {"use_overtaking": False},
}


def main(variant: str = "full") -> None:
    rows = []
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    results = pd.read_parquet(PROC / "results.parquet")
    base = StrategyEngine.from_processed()

    r26 = dry[dry["year"] == 2026]
    rounds = sorted(r26["round"].unique())
    print(f"2026 races in dataset: {len(rounds)} (rounds {rounds[0]}–{rounds[-1]})\n")

    hdr = (f"{'race':<22}{'°C':>5}{'eng':>5}{'win':>5}{'fld':>5}  "
           f"{'engine pick':<14}{'winner':<12}{'vsWin':>7}{'vsFld':>7}{'degMAE':>8}")
    print(hdr)
    print("-" * len(hdr))

    stops_hit = tyre_hit = field_hit = deg_maes = one_stop_hit = 0
    n = 0
    for rnd in rounds:
        race = r26[r26["round"] == rnd]
        track = str(race["event_name"].iloc[0])
        win = results[(results.year == 2026) & (results["round"] == rnd) & (results.position == 1)]
        if win.empty or track not in base.total_laps_by_track:
            continue
        winner = str(win["driver"].iloc[0])
        wseq, wpits = winner_strategy(race, winner)
        if not wseq:
            continue

        # Walk-forward: the whole engine as a strategist had it before this
        # race. Every calibration (wear, pit loss, safety car and VSC, stint and
        # set limits, overtaking) sees only earlier races, plus this weekend's
        # practice. This replaced leave-one-race-out, which refitted wear alone
        # and let the rest see this race and every later one (METHODOLOGY §26).
        eng = StrategyEngine.from_processed(as_of=(2026, int(rnd)))
        # The race distance is published in advance; a circuit new to the data
        # (Madrid, Kuala Lumpur) has no earlier laps to read it from.
        eng.total_laps_by_track[track] = base.total_laps_by_track[track]
        loo = eng._model_for(2026)
        temp = track_temp(2026, int(rnd))
        from f1se.data.race_rules import max_stint_laps  # official caps (Qatar)
        cap = max_stint_laps(2026, str(race["event_name"].iloc[0]))
        rec = eng.recommend(track, season=2026, n_runs=3000, track_temp=temp,
                            max_stint_laps=cap, max_stops=3 if cap else 2,
                            **VARIANTS[variant])["best"]

        # Degradation: actual (this race) vs leave-one-out model, per compound.
        slopes = fit_stint_slopes(race.assign(race=track))
        med = slopes.groupby("compound")["slope_s_per_lap"].median()
        errs = [abs(med[c] - loo.slope(c, track)) for c in COMPS if c in med.index]
        deg_mae = float(np.mean(errs)) if errs else float("nan")

        # Field-dominant stop count (the strategy most of the field actually ran).
        field_stops = (race.groupby("driver", observed=True)["stint"].nunique() - 1)
        field_mode = int(Counter(field_stops).most_common(1)[0][0])

        eng_stops = len(rec["pit_laps"])
        stops_match = eng_stops == len(wpits)
        tyre_match = Counter(rec["compounds"]) == Counter(wseq)
        field_match = eng_stops == field_mode
        stops_hit += stops_match
        tyre_hit += tyre_match
        field_hit += field_match
        one_stop_hit += field_mode == 1   # the dumb baseline: always call one stop
        rows.append({"round": int(rnd), "race": track, "engine_stops": eng_stops,
                     "field_stops": field_mode, "winner_stops": len(wpits),
                     "engine_compounds": "-".join(rec["compounds"]),
                     "engine_pit_laps": "-".join(map(str, rec["pit_laps"])),
                     "winner_compounds": "-".join(wseq), "deg_mae": deg_mae})
        deg_maes += deg_mae
        n += 1

        print(f"{track[:21]:<22}{(temp if temp else 0):>5.0f}{eng_stops:>5}{len(wpits):>5}{field_mode:>5}  "
              f"{'-'.join(c[0] for c in rec['compounds']):<14}{'-'.join(c[0] for c in wseq):<12}"
              f"{'OK' if stops_match else 'x':>7}{'OK' if field_match else 'x':>7}{deg_mae:>8.4f}")

    print("-" * len(hdr))
    print(f"\nAggregate over {n} races  (eng/win/fld = engine/winner/field-dominant stop count):")
    print(f"  stop-count vs winner        : {stops_hit}/{n} ({100*stops_hit/n:.0f}%)")
    print(f"  stop-count vs field-dominant : {field_hit}/{n} ({100*field_hit/n:.0f}%)")
    print(f"  baseline 'always one stop'   : {one_stop_hit}/{n} ({100*one_stop_hit/n:.0f}%)  <- the bar to beat")
    print(f"  exact tyre set vs winner     : {tyre_hit}/{n} ({100*tyre_hit/n:.0f}%)")
    print(f"  degradation MAE (walk-forward): {deg_maes/n:.4f} s/lap")
    out = PROJECT_ROOT / "analysis" / "figures" / f"backtest_2026_{variant}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  wrote {out.name}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
