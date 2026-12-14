"""The LSTM's 2026 result, per race, instead of one lucky number.

The advertised "+18% vs persistence on a fully unseen race" is a single race
(Austria). One race is a data point, not a result — it could as easily have been
a bad one. The model trains on ``year <= 2024`` and never sees 2026 at all, so
every 2026 race is a genuine unseen test and there are now eleven of them.

Reports the win over persistence race by race, with mean, spread, median and
win-rate. Also carries the rolling-slope baseline, since beating "repeat the
last lap" is a low bar and the trend extrapolation is the harder one.

    python analysis/phase_2026_lstm_perrace.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1se.config import PROJECT_ROOT
from f1se.models.lap_time import (
    STINT_KEYS,
    TARGET_COL,
    NumpyLapForecaster,
    _stint_arrays,
    build_sequence_windows,
)

PROC = PROJECT_ROOT / "data" / "processed"


def smoothing_preds(laps: pd.DataFrame, window: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Exponential smoothing over each stint's pace so far, at exactly the
    windows build_sequence_windows produces (same stints, same lap t)."""
    laps = laps.dropna(subset=["tyre_life", TARGET_COL])
    pred, true = [], []
    for _, grp in laps.groupby(list(STINT_KEYS), observed=True):
        if len(grp) < window + 1:
            continue
        pace = _stint_arrays(grp)[1]
        level = pace[0]
        for t in range(1, len(pace)):
            if t - 1 >= window - 1:                  # window ends at t-1, predicts t
                pred.append(level)
                true.append(pace[t])
            level = alpha * pace[t] + (1 - alpha) * level
    return np.asarray(pred), np.asarray(true)


def choose_alpha(laps: pd.DataFrame, window: int) -> float:
    """Smoothing weight chosen on 2023-25 only, before 2026 is looked at."""
    best = None
    for a in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        p, y = smoothing_preds(laps, window, a)
        mae = float(np.mean(np.abs(p - y)))
        if best is None or mae < best[1]:
            best = (a, mae)
    return best[0]


def main() -> int:
    model = NumpyLapForecaster.load(PROC / "lstm_nextlap.npz")
    dry = pd.read_parquet(PROC / "dry_laps.parquet")
    d26 = dry[dry.year >= 2026]
    if d26.empty:
        print("no 2026 laps")
        return 1

    alpha = choose_alpha(dry[dry.year < 2026], model.window)
    print(f"exponential smoothing weight chosen on 2023-25: alpha = {alpha}\n")
    rows = []
    for rnd, race in d26.groupby("round"):
        w = build_sequence_windows(race, window=model.window)
        if len(w.y_next) < 30:
            continue
        pred = w.y_curr + model.predict_delta(w.X)
        mae_lstm = float(np.mean(np.abs(pred - w.y_next)))
        mae_pers = float(np.mean(np.abs(w.y_curr - w.y_next)))          # repeat last lap
        mae_slope = float(np.mean(np.abs(w.slope_next - w.y_next)))     # extrapolate trend
        es_p, es_y = smoothing_preds(race, model.window, alpha)
        assert len(es_y) == len(w.y_next) and np.allclose(np.sort(es_y), np.sort(w.y_next))
        mae_es = float(np.mean(np.abs(es_p - es_y)))                    # exponential smoothing
        rows.append({
            "round": int(rnd),
            "event": str(race["event_name"].iloc[0])[:26],
            "n": len(w.y_next),
            "lstm": mae_lstm, "persist": mae_pers, "slope": mae_slope, "smooth": mae_es,
            "vs_persist_%": 100 * (mae_pers - mae_lstm) / mae_pers,
            "vs_slope_%": 100 * (mae_slope - mae_lstm) / mae_slope,
            "vs_smooth_%": 100 * (mae_es - mae_lstm) / mae_es,
        })

    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))

    vp, vs = t["vs_persist_%"], t["vs_slope_%"]
    print(f"\nover {len(t)} unseen 2026 races — improvement vs persistence:")
    print(f"  mean   {vp.mean():+.1f}%     median {vp.median():+.1f}%")
    print(f"  spread {vp.min():+.1f}% to {vp.max():+.1f}%   (sd {vp.std():.1f})")
    print(f"  beats persistence in {int((vp > 0).sum())}/{len(t)} races")
    print(f"\nvs rolling-slope baseline: mean {vs.mean():+.1f}%, "
          f"beats it in {int((vs > 0).sum())}/{len(t)} races")

    pooled_l = float(np.average(t["lstm"], weights=t["n"]))
    pooled_p = float(np.average(t["persist"], weights=t["n"]))
    print(f"\npooled over all {int(t['n'].sum())} windows: "
          f"LSTM {pooled_l:.4f} vs persistence {pooled_p:.4f} "
          f"({100 * (pooled_p - pooled_l) / pooled_p:+.1f}%)")
    best = t.loc[vp.idxmax()]
    print(f"\nthe headline single race was the best case: {best['event']} "
          f"at {best['vs_persist_%']:+.1f}%")
    vsm = t["vs_smooth_%"]
    print(f"\nvs exponential smoothing (alpha {alpha}): mean {vsm.mean():+.1f}%, "
          f"beats it in {int((vsm > 0).sum())}/{len(t)} races")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
