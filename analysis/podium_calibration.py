r"""Are the podium probabilities trustworthy, and does a rating baseline beat the model? (§27)

ROC-AUC says the model ranks drivers well; it says nothing about whether "30%"
means 30%. This scores the reporting model (trained before 2026) on 2026 with
the Brier score, log loss and a reliability table, and checks that each race's
probabilities add up to about three. If they don't, it fits an isotonic
calibration on 2025 (predicted by a model trained before 2025) and applies it
to 2026, so 2026 is never used to calibrate itself.

It also adds the baselines an external review asked for: an Elo rating per
driver, updated after every race from the finishing order (K fixed at 16 in
advance, not tuned), and the top three by rating; and a grid-adjusted Elo
(§30), where each start slot is worth G rating points both when predicting and
when updating, so the rating measures what a driver does beyond their grid
slot. G is chosen on 2024-25 and 2026 is scored once.

    .venv\Scripts\python.exe analysis/podium_calibration.py
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

from f1se.config import PROJECT_ROOT
from f1se.standalone.podium import FEATURE_COLS, build_features

PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0)
K_ELO = 16.0


def fit(train: pd.DataFrame) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(**PARAMS).fit(train[FEATURE_COLS], train["podium"])


def elo_before_each_race(results: pd.DataFrame, grid_pts: float = 0.0) -> pd.DataFrame:
    """Each driver's rating going into each race (pairwise Elo on finishing order).

    ``elo`` is the rating; ``elo_adj`` adds ``grid_pts`` rating points per grid
    slot ahead of last (``grid_pts`` = 0 is plain Elo). The same adjusted score
    sets the expected result in the update, so a pole-sitter who wins gains
    little and a driver who climbs from the back gains a lot.
    """
    rating: dict[str, float] = {}
    out = []
    for (y, r), race in results.sort_values(["year", "round"]).groupby(["year", "round"], sort=False):
        grid = race.set_index("driver")["grid"].fillna(0).replace(0, 22).clip(upper=22).to_dict()

        def adj(d, grid=grid):
            return rating.get(d, 1500.0) + grid_pts * (22 - grid.get(d, 22))
        for d in race["driver"]:
            out.append({"year": y, "round": r, "driver": d, "elo": rating.get(d, 1500.0), "elo_adj": adj(d)})
        race = race.dropna(subset=["position"])
        order = list(race.sort_values("position")["driver"])
        delta = dict.fromkeys(order, 0.0)
        n = len(order)
        for a, b in combinations(order, 2):          # a finished ahead of b
            ea = 1 / (1 + 10 ** ((adj(b) - adj(a)) / 400))
            delta[a] += K_ELO * (1 - ea) / (n - 1)
            delta[b] -= K_ELO * (1 - ea) / (n - 1)
        for d, v in delta.items():
            rating[d] = rating.get(d, 1500.0) + v
    return pd.DataFrame(out)


def podium_hits(results: pd.DataFrame, scores: pd.DataFrame, col: str, years) -> int:
    """Podium slots hit by the top three of ``col`` over the given seasons."""
    t = results[results.year.isin(years)].merge(scores, on=["year", "round", "driver"])
    t["podium"] = t["position"] <= 3
    return int(sum(g.nlargest(3, col)["podium"].sum() for _, g in t.groupby(["year", "round"])))


def reliability(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    bins = pd.cut(p, [0, .05, .15, .3, .5, .7, 1.0], include_lowest=True)
    t = pd.DataFrame({"bin": bins, "p": p, "y": y}).groupby("bin", observed=True)
    return t.agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).round(3)


def reliability_chart(y: np.ndarray, p: np.ndarray, path, title: str) -> None:
    """Predicted vs observed podium rate per bin, 95% Wilson intervals, n labelled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = reliability(y, p).reset_index()
    k, n = t["observed"] * t["n"], t["n"]
    z = 1.96
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    ink, muted, blue = "#1a1a1a", "#6b6b6b", "#257de0"
    fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=150)
    ax.plot([0, 1], [0, 1], ls=(0, (4, 4)), lw=1, color=muted, zorder=1)
    ax.text(0.50, 0.53, "perfectly calibrated", color=muted, fontsize=8, ha="center", rotation=45,
            rotation_mode="anchor")
    ax.errorbar(t["predicted"], t["observed"], yerr=[t["observed"] - (centre - half), centre + half - t["observed"]],
                fmt="none", ecolor=blue, elinewidth=1.5, capsize=0, alpha=0.45, zorder=2)
    ax.scatter(t["predicted"], t["observed"], s=64, color=blue, edgecolor="white", linewidth=2, zorder=3)
    for _, r in t.iterrows():
        ax.annotate(f"{int(r['n'])} drivers", (r["predicted"], r["observed"]),
                    xytext=(8, 6) if r["observed"] < 0.05 else (8, -3),
                    textcoords="offset points", fontsize=8, color=muted)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted podium chance (bin average)",
           ylabel="Share who made the podium")
    ax.set_title(title, loc="left", fontsize=11, color=ink)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=muted, labelsize=8)
    ax.xaxis.label.set_color(ink)
    ax.yaxis.label.set_color(ink)
    ax.grid(color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.005, "Lines: 95% interval for the observed share. Model trained on 2023-25, never on 2026.",
             fontsize=7, color=muted)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def report(name: str, y: np.ndarray, p: np.ndarray, race_ids: np.ndarray) -> None:
    sums = pd.Series(p).groupby(race_ids).sum()
    print(f"{name}: Brier {brier_score_loss(y, p):.4f}  log loss {log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)):.4f}  "
          f"per-race sum of probabilities: mean {sums.mean():.2f} (range {sums.min():.2f}-{sums.max():.2f}, ideal 3)")


def main() -> None:
    res = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "results.parquet")
    feats = build_features(res, recency_halflife=4.0)
    s26 = feats[feats.year == 2026].copy()
    model = fit(feats[feats.year < 2026])
    s26["p"] = model.predict_proba(s26[FEATURE_COLS])[:, 1]
    y, rid = s26["podium"].to_numpy(), s26["round"].to_numpy()

    print("2026, reporting model (never trained on 2026):")
    report("  raw       ", y, s26["p"].to_numpy(), rid)
    print(reliability(y, s26["p"].to_numpy()).to_string())
    reliability_chart(y, s26["p"].to_numpy(), PROJECT_ROOT / "analysis" / "figures" / "podium_reliability_2026.png",
                      f"Podium model, 2026: {len(y)} driver-races, walk-forward")

    # Calibrate on 2025 only: a model trained before 2025, predicting 2025.
    s25 = feats[feats.year == 2025]
    p25 = fit(feats[feats.year < 2025]).predict_proba(s25[FEATURE_COLS])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p25, s25["podium"])
    s26["p_cal"] = iso.predict(s26["p"])
    report("  calibrated", y, s26["p_cal"].to_numpy(), rid)
    print(reliability(y, s26["p_cal"].to_numpy()).to_string())
    print(f"  base rate: always predict {y.mean():.3f} -> Brier {brier_score_loss(y, np.full(len(y), y.mean())):.4f}")

    # Parameter-free: exactly three drivers make the podium, so scale each race
    # to sum to three (capped at 1, then re-spread once).
    def to_three(g: pd.Series) -> pd.Series:
        q = (g * 3 / g.sum()).clip(upper=1.0)
        free = q < 1.0
        q[free] *= (3 - q[~free].sum()) / q[free].sum()
        return q.clip(upper=1.0)
    s26["p_sum3"] = s26.groupby("round")["p"].transform(to_three)
    report("  sum-to-3  ", y, s26["p_sum3"].to_numpy(), rid)
    print(reliability(y, s26["p_sum3"].to_numpy()).to_string())

    # Baselines on podium slots (hit@3), 2026.
    elo = elo_before_each_race(res)
    s26 = s26.merge(elo, on=["year", "round", "driver"], how="left")
    def hits(col: str, ascending: bool) -> int:
        return int(sum(g.sort_values(col, ascending=ascending).head(3)["podium"].sum()
                       for _, g in s26.groupby("round")))
    print("\npodium slots hit in 2026 (of 69):")
    print(f"  model        {hits('p', False)}")
    print(f"  grid order   {hits('grid', True)}")
    print(f"  Elo rating   {hits('elo', False)}")

    # Grid-adjusted Elo: rating points per grid slot chosen on 2024-25 only
    # (2023 is the rating's burn-in season), then 2026 scored once.
    dev = {g: podium_hits(res, elo_before_each_race(res, g), "elo_adj", [2024, 2025])
           for g in (0, 5, 10, 15, 20, 30, 40, 60, 80, 120)}
    best = max(dev, key=lambda g: (dev[g], -g))
    print("  grid-adjusted Elo, 2024-25 podium slots (of 144) by points per grid slot: "
          + ", ".join(f"{g}: {h}" for g, h in dev.items()))
    test = podium_hits(res, elo_before_each_race(res, best), "elo_adj", [2026])
    print(f"  grid-adj Elo {test}   (G = {best} rating points per grid slot, chosen on 2024-25)")
    neg_grid = res.assign(neg_grid=-res.grid.replace(0, 22))[["year", "round", "driver", "neg_grid"]]
    print(f"  (on 2024-25: grid order {podium_hits(res, neg_grid, 'neg_grid', [2024, 2025])})")


if __name__ == "__main__":
    main()
