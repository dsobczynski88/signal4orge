"""Classification, calibration, and investor metrics on out-of-sample predictions.

Prediction frames have one row per test company-quarter with ``now_q``, ``y`` (the 0/1
target), ``p`` (predicted probability), ``base_rate``, ``forward_return``, and
``r_clipped``.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from research.landmine import config

MIN_QUARTER_ROWS = 100
PORTFOLIO_SIZE = 20
PORTFOLIO_DRAWS = 400
PORTFOLIO_MIN_ROWS = 300
EXCLUDED_TOP_DECILES = 2


def per_quarter_auc(pred: pd.DataFrame, score: str = "p") -> pd.Series:
    """AUC inside each nowcast quarter with at least ``MIN_QUARTER_ROWS`` rows and both classes."""
    out = {}
    for q, g in pred.groupby("now_q"):
        if len(g) >= MIN_QUARTER_ROWS and g["y"].nunique() == 2:
            out[q] = roc_auc_score(g["y"], g[score])
    return pd.Series(out, name="auc", dtype=float)


def risk_decile(pred: pd.DataFrame, score: str = "p") -> pd.Series:
    """Predicted-risk tenth inside each quarter, 0 = safest, 9 = riskiest."""
    return pred.groupby("now_q")[score].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)
    )


def top_share_hit_rate(pred: pd.DataFrame, share: float, score: str = "p") -> float:
    """Mean over quarters of the target rate among the ``share`` highest-risk names."""
    rates = []
    for _, g in pred.groupby("now_q"):
        if len(g) < MIN_QUARTER_ROWS:
            continue
        n = max(1, int(round(share * len(g))))
        rates.append(g.nlargest(n, score)["y"].mean())
    return float(np.mean(rates))


def classification_summary(pred: pd.DataFrame, score: str = "p") -> dict[str, float]:
    qa = per_quarter_auc(pred, score)
    brier = brier_score_loss(pred["y"], pred[score].clip(0, 1))
    ref = brier_score_loss(pred["y"], pred["base_rate"])
    return {
        "rows": int(len(pred)),
        "quarters": int(pred["now_q"].nunique()),
        "base_rate": float(pred["y"].mean()),
        "auc": float(roc_auc_score(pred["y"], pred[score])),
        "pr_auc": float(average_precision_score(pred["y"], pred[score])),
        "quarter_auc_mean": float(qa.mean()),
        "quarter_auc_min": float(qa.min()),
        "quarters_auc_above_070": float((qa > 0.70).mean()),
        "top10_hit_rate": top_share_hit_rate(pred, 0.10, score),
        "top20_hit_rate": top_share_hit_rate(pred, 0.20, score),
        "brier": float(brier),
        "brier_skill": float(1 - brier / ref),
    }


def reliability_table(pred: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability against the observed rate, by predicted-probability tenth."""
    b = pd.qcut(pred["p"].rank(method="first"), bins, labels=False)
    t = pred.groupby(b).agg(rows=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean"))
    t.index.name = "probability_tenth"
    return t


def breakdown(pred: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for key, g in pred.groupby(by):
        if g["y"].nunique() < 2:
            continue
        qa = per_quarter_auc(g)
        rows.append(
            {
                by: key,
                "rows": int(len(g)),
                "auc": float(roc_auc_score(g["y"], g["p"])),
                "quarter_auc_mean": float(qa.mean()) if len(qa) else np.nan,
                "top10_hit_rate": top_share_hit_rate(g, 0.10) if len(qa) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def decile_table(pred: pd.DataFrame, score: str = "p") -> pd.DataFrame:
    """Outcomes by predicted-risk tenth, each statistic averaged over quarters."""
    d = pred.assign(decile=risk_decile(pred, score))
    d["log_growth"] = np.log1p(d["r_clipped"].clip(lower=-0.99))
    per_q = d.groupby(["now_q", "decile"]).agg(
        mean_return=("r_clipped", "mean"),
        median_return=("r_clipped", "median"),
        mean_log_growth=("log_growth", "mean"),
        loss_25_or_worse=("r_clipped", lambda s: float((s <= -0.25).mean())),
        gain_50_or_better=("r_clipped", lambda s: float((s >= 0.5).mean())),
        target_rate=("y", "mean"),
    )
    t = per_q.groupby("decile").mean()
    t.index.name = "risk_tenth"
    return t


def portfolio_draws(
    pred: pd.DataFrame,
    score: str = "p",
    size: int = PORTFOLIO_SIZE,
    draws: int = PORTFOLIO_DRAWS,
    seed: int = config.SEED,
) -> dict[str, np.ndarray]:
    """Random equal-weight portfolio returns, shaped ``(quarters, draws)`` per pool.

    ``all`` draws from every name in the quarter, ``ex_top2`` from the safer eight
    risk tenths. Each quarter with at least ``PORTFOLIO_MIN_ROWS`` names gets ``draws``
    portfolios of ``size`` names per pool, drawn with replacement.
    """
    rng = np.random.default_rng(seed)
    d = pred.assign(decile=risk_decile(pred, score))
    results: dict[str, list[np.ndarray]] = {"all": [], "ex_top2": []}
    for _, g in d.groupby("now_q"):
        if len(g) < PORTFOLIO_MIN_ROWS:
            continue
        pools = {
            "all": g["r_clipped"].to_numpy(),
            "ex_top2": g.loc[g["decile"] < 10 - EXCLUDED_TOP_DECILES, "r_clipped"].to_numpy(),
        }
        for name, r in pools.items():
            idx = rng.integers(0, len(r), size=(draws, size))
            results[name].append(r[idx].mean(axis=1))
    return {name: np.stack(arrs) for name, arrs in results.items()}


def portfolio_simulation(pred: pd.DataFrame, score: str = "p") -> pd.DataFrame:
    """Summary of ``portfolio_draws``. The spread is the standard deviation across
    portfolios within a quarter, averaged over quarters."""
    rows = []
    for name, a in portfolio_draws(pred, score).items():
        rows.append(
            {
                "pool": name,
                "quarters": a.shape[0],
                "mean_return": float(a.mean()),
                "median_return": float(np.median(a)),
                "p5_return": float(np.percentile(a, 5)),
                "share_worse_than_minus15": float((a <= -0.15).mean()),
                "spread_within_quarter": float(a.std(axis=1).mean()),
                "mean_log_growth": float(np.log1p(a.clip(-0.99)).mean()),
            }
        )
    return pd.DataFrame(rows).set_index("pool")


def go_no_go(
    summary: dict[str, float],
    quarter_auc: pd.Series,
    crash_quarters: set[int],
    portfolio: pd.DataFrame,
    b2_quarter_auc_mean: float,
    b3_quarter_auc_mean: float,
) -> pd.DataFrame:
    """The protocol's five bars, evaluated on the confirmation window."""
    non_crash = quarter_auc[~quarter_auc.index.isin(crash_quarters)]
    spread_cut = 1 - portfolio.loc["ex_top2", "spread_within_quarter"] / portfolio.loc["all", "spread_within_quarter"]
    growth_change = portfolio.loc["ex_top2", "mean_log_growth"] - portfolio.loc["all", "mean_log_growth"]
    bars = [
        (
            "1. Pooled AUC >= 0.75 and no non-crash quarter below 0.65",
            f"AUC {summary['auc']:.3f}; lowest non-crash quarter {non_crash.min():.3f}",
            summary["auc"] >= 0.75 and non_crash.min() >= 0.65,
        ),
        (
            "2. Riskiest tenth's hit rate >= 30%",
            f"{summary['top10_hit_rate']:.1%}",
            summary["top10_hit_rate"] >= 0.30,
        ),
        ("3. Brier skill > 0", f"{summary['brier_skill']:+.3f}", summary["brier_skill"] > 0),
        (
            "4. Spread cut >= 25% and log growth down <= 0.2 pp per quarter",
            f"spread cut {spread_cut:.1%}; log growth change {growth_change * 100:+.2f} pp",
            spread_cut >= 0.25 and growth_change >= -0.002,
        ),
        (
            "5. B3 beats B2 on mean per-quarter AUC (keeps size features; does not block go)",
            f"B3 {b3_quarter_auc_mean:.3f} vs B2 {b2_quarter_auc_mean:.3f}",
            b3_quarter_auc_mean > b2_quarter_auc_mean,
        ),
    ]
    return pd.DataFrame(bars, columns=["bar", "result", "passed"])
