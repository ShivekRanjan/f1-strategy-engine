r"""Score "safety car out: pit now?" calls against what cars did (METHODOLOGY §36).

Reads analysis/figures/sc_pit_decisions_<year>.csv. Models, all logistic:

  * base rate      : always the average pit share;
  * simple rule    : safety car or VSC, tyre age, laps left, stops made (the
                     SC/VSC flag was added after the first dev run showed the
                     engine's edge came from it: a stronger baseline);
  * engine         : the engine's pit-now margin and the stop's discount (its
                     weight is how much of the discount survives rivals pitting too);
  * engine + simple: both, to see whether the engine adds information.

Rule, fixed before results: the engine call is adopted if, on 2024-25 (5-fold
cross-validation grouped by race), its log loss beats the simple rule's.
Then every model is fitted on 2024-25 and 2026 is scored once.

    .venv\Scripts\python.exe analysis/sc_pit_score.py dev     # 2024-25 cross-validation
    .venv\Scripts\python.exe analysis/sc_pit_score.py test    # fit 2024-25, score 2026
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from f1se.config import PROJECT_ROOT

FIG = PROJECT_ROOT / "analysis" / "figures"
MODELS = {
    "SC or VSC only": ["is_sc"],
    "simple rule": ["is_sc", "tyre_age", "laps_left", "stops"],
    "engine margin only": ["margin_s"],
    "engine": ["margin_s", "discount_s"],
    "engine + simple": ["margin_s", "is_sc", "tyre_age", "laps_left", "stops"],
    # Chosen on 2024-25 from six engine variants: under a full safety car the
    # engine had no signal (cars pit ~60% whatever it says: track position and
    # everyone pitting together, which a one-car model can't see); under a VSC
    # it did. So its probability is used under a VSC only.
    "engine under VSC": ["is_sc", "p_vsc"],
}


def load(years) -> pd.DataFrame:
    t = pd.concat([pd.read_csv(FIG / f"sc_pit_decisions_{y}.csv") for y in years], ignore_index=True)
    return t.assign(laps_left=t.total - t.lap, race_id=t.year * 100 + t["round"], y=t.pitted.astype(int),
                    is_sc=(t.kind == "SC").astype(int),
                    p_vsc=t.p_quicker * (t.kind == "VSC"))


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str] | None) -> np.ndarray:
    if not cols:
        return np.full(len(test), train.y.mean())
    m = LogisticRegression(C=1e6, max_iter=2000).fit(train[cols], train.y)
    return m.predict_proba(test[cols])[:, 1]


def scores(y, p) -> str:
    return (f"log loss {log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)):.3f}  Brier {brier_score_loss(y, p):.3f}  "
            f"AUC {roc_auc_score(y, p):.3f}")


def main(mode: str) -> None:
    dev = load([2024, 2025])
    print(f"2024-25: {len(dev)} decisions in {dev.race_id.nunique()} races, "
          f"{dev.groupby(['race_id', 'lap']).ngroups} neutralisations; pitted {dev.y.mean():.0%}")
    print(f"  engine as it stands (pit if margin > 0): right {((dev.margin_s > 0) == dev.y).mean():.0%}, "
          f"pits {(dev.margin_s > 0).mean():.0%} of cars")
    models = {"base rate": None, **MODELS}
    if mode == "dev":
        for name, cols in models.items():
            p = np.empty(len(dev))
            for tr, te in GroupKFold(5).split(dev, groups=dev.race_id):
                p[te] = fit_predict(dev.iloc[tr], dev.iloc[te], cols)
            print(f"  {name:<16} {scores(dev.y, p)}")
        m = LogisticRegression(C=1e6, max_iter=2000).fit(dev[MODELS["engine"]], dev.y)
        b, c = m.coef_[0]
        print(f"  engine fit: margin weight {b:.3f}/s, discount weight {c:.3f}/s -> "
              f"share of the discount kept over rivals {1 + c / b:.0%}" if b > 0 else f"  engine fit {m.coef_}")
    else:
        test = load([2026])
        print(f"2026: {len(test)} decisions; pitted {test.y.mean():.0%}")
        for name, cols in models.items():
            print(f"  {name:<16} {scores(test.y, fit_predict(dev, test, cols))}")


if __name__ == "__main__":
    main(sys.argv[1])
