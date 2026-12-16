"""Screening and confirmation runs for the landmine study.

``--stage screen`` runs the B0-B4 ladder on test years 2014-2023, plus ablations,
secondary targets, and permutation importance. It freezes the final model by the
protocol's selection rule and records it in ``PROTOCOL.md``.

``--stage confirm`` scores the frozen model on 2024-2025 once, evaluates the go/no-go
bars, scores the latest quarter, and writes ``research/reports/landmine/summary.md``.
"""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from research.landmine import config, metrics, models  # noqa: E402
from research.landmine.reporting import md_table, write_report  # noqa: E402

PRIMARY = "y_bottom10"
TABLES = config.REPORT_DIR / "tables"
FIGURES = config.REPORT_DIR / "figures"
FROZEN_JSON = config.REPORT_DIR / "frozen_model.json"
CONFIRMED_MARKER = config.REPORT_DIR / "confirmation_scored.json"
PROTOCOL = Path(__file__).with_name("PROTOCOL.md")
IMPORTANCE_SAMPLE = 20_000
LATEST_MIN_ROWS = 1_000

SUMMARY_COLUMNS = {
    "auc": "AUC",
    "pr_auc": "PR-AUC",
    "quarter_auc_mean": "mean quarter AUC",
    "quarter_auc_min": "lowest quarter AUC",
    "quarters_auc_above_070": "quarters above 0.70",
    "top10_hit_rate": "riskiest-tenth hit rate",
    "top20_hit_rate": "riskiest-fifth hit rate",
    "brier_skill": "Brier skill",
}


def _log(t0: float, msg: str) -> None:
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def _save(name: str, df: pd.DataFrame, index: bool = False) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index)


def _load(name: str, index_col=None) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv", index_col=index_col)


def _run(spec: models.ModelSpec, data: pd.DataFrame, years: tuple[int, ...], stage: str, target: str = PRIMARY):
    pred = models.walk_forward_predict(spec, data, years, target)
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    tag = spec.name.replace(" ", "_")
    pred.to_parquet(config.PREDICTIONS_DIR / f"{stage}_{tag}_{target}.parquet", index=False)
    return pred


def _ladder_table(preds: dict[str, pd.DataFrame], specs: dict[str, models.ModelSpec]) -> pd.DataFrame:
    rows = []
    for name, pred in preds.items():
        s = metrics.classification_summary(pred)
        spec = specs[name]
        rows.append(
            {
                "model": name,
                "kind": spec.kind + (" + isotonic" if spec.calibrated else ""),
                "features": len(spec.features),
                "rows": s["rows"],
                **{label: s[key] for key, label in SUMMARY_COLUMNS.items()},
            }
        )
    return pd.DataFrame(rows)


def _quarter_auc_table(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    t = pd.DataFrame({name: metrics.per_quarter_auc(p) for name, p in preds.items()})
    t.index = [config.quarter_label(q) for q in t.index]
    t.index.name = "quarter"
    return t


def _importance(spec: models.ModelSpec, data: pd.DataFrame, year: int) -> pd.DataFrame:
    start = year * 4
    train = data[data["now_q"] < start]
    test = data[data["now_year"] == year]
    model, _ = models.fit_model(spec, train, PRIMARY, start)
    sample = test.sample(min(IMPORTANCE_SAMPLE, len(test)), random_state=config.SEED)
    r = permutation_importance(
        model,
        sample[list(spec.features)],
        sample[PRIMARY].astype(int),
        scoring="roc_auc",
        n_repeats=3,
        random_state=config.SEED,
    )
    group_of = {f: g for g, cols in config.FEATURE_GROUPS.items() for f in cols}
    t = pd.DataFrame(
        {
            "feature": list(spec.features),
            "group": [group_of.get(f, "") for f in spec.features],
            "auc_drop": r.importances_mean,
            "auc_drop_sd": r.importances_std,
        }
    )
    return t.sort_values("auc_drop", ascending=False).reset_index(drop=True)


def _record_frozen_in_protocol(frozen: dict) -> None:
    text = PROTOCOL.read_text(encoding="utf-8")
    head = text.split("## Frozen model")[0]
    sel = frozen["selection"]
    spec = frozen["spec"]
    section = f"""## Frozen model

Recorded by `run_study.py --stage screen` on {frozen["frozen_at"]}, before the confirmation window was scored.

- Screening mean per-quarter AUC: B2 {sel["B2_quarter_auc_mean"]:.4f}, B3 {sel["B3_quarter_auc_mean"]:.4f}. By the selection rule, the frozen model is **B4 built on {frozen["base"]}**.
- Kind: `{spec["kind"]}` with isotonic calibration on the last {config.CALIBRATION_QUARTERS} training quarters.
- Features ({len(spec["features"])}): {", ".join(f"`{f}`" for f in spec["features"])}.
- The full specification is in `research/reports/landmine/frozen_model.json`.
"""
    PROTOCOL.write_text(head + section, encoding="utf-8")


def screen() -> None:
    t0 = time.time()
    df = models.load_frame()
    data = models.modeling_rows(df, PRIMARY)
    specs = models.ladder()
    _log(t0, f"{len(data):,} modeling rows; screening years {config.SCREEN_YEARS[0]}-{config.SCREEN_YEARS[-1]}")

    preds = {}
    for name in ("B0", "B1", "B2", "B3"):
        preds[name] = _run(specs[name], data, config.SCREEN_YEARS, "screen")
        _log(t0, f"{name}: mean quarter AUC {metrics.per_quarter_auc(preds[name]).mean():.4f}")

    qa_b2 = float(metrics.per_quarter_auc(preds["B2"]).mean())
    qa_b3 = float(metrics.per_quarter_auc(preds["B3"]).mean())
    base_name = "B3" if qa_b3 > qa_b2 else "B2"
    frozen_spec = models.calibrated_spec(specs[base_name])
    specs["B4"] = frozen_spec
    preds["B4"] = _run(frozen_spec, data, config.SCREEN_YEARS, "screen")
    _log(t0, f"B4 on {base_name}: mean quarter AUC {metrics.per_quarter_auc(preds['B4']).mean():.4f}")

    ladder = _ladder_table(preds, specs)
    _save("screen_ladder", ladder)
    _save("screen_quarter_auc", _quarter_auc_table(preds), index=True)

    b3_qa = metrics.per_quarter_auc(preds["B3"]).mean()
    ablation = []
    for group, cols in config.FEATURE_GROUPS.items():
        feats = tuple(f for f in specs["B3"].features if f not in cols)
        if group == "size_liquidity":
            pred = preds["B2"]
        else:
            pred = _run(models.ModelSpec(f"B3 without {group}", feats, "hgb"), data, config.SCREEN_YEARS, "screen")
        qa = metrics.per_quarter_auc(pred).mean()
        ablation.append(
            {
                "dropped_group": group,
                "features_left": len(feats),
                "mean quarter AUC": qa,
                "change vs B3": qa - b3_qa,
            }
        )
        _log(t0, f"ablation without {group}: {qa:.4f}")
    ablation = pd.DataFrame(ablation)
    _save("screen_ablation", ablation)

    secondary = []
    for target in ("y_loss25", "y_excess_loss25"):
        d = models.modeling_rows(df, target)
        pred = _run(specs[base_name], d, config.SCREEN_YEARS, "screen", target)
        s = metrics.classification_summary(pred)
        qa = metrics.per_quarter_auc(pred)
        secondary.append(
            {
                "target": target,
                "model": base_name,
                "base rate": s["base_rate"],
                "AUC": s["auc"],
                "mean quarter AUC": s["quarter_auc_mean"],
                "lowest quarter AUC": s["quarter_auc_min"],
                "lowest quarter": config.quarter_label(int(qa.idxmin())),
                "riskiest-tenth hit rate": s["top10_hit_rate"],
            }
        )
        _log(t0, f"secondary {target}: AUC {s['auc']:.4f}")
    secondary = pd.DataFrame(secondary)
    _save("screen_secondary", secondary)

    importance = _importance(specs[base_name], data, config.SCREEN_YEARS[-1])
    _save("screen_importance", importance)
    _log(t0, "permutation importance done")

    b4 = preds["B4"]
    _save("screen_reliability", metrics.reliability_table(b4), index=True)
    _save("screen_era", metrics.breakdown(b4, "era"))
    _save("screen_vix", metrics.breakdown(b4, "vix_regime"))
    _save("screen_deciles", metrics.decile_table(b4), index=True)
    _save("screen_portfolio", metrics.portfolio_simulation(b4), index=True)

    frozen = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "name": "B4",
        "base": base_name,
        "target": PRIMARY,
        "spec": asdict(frozen_spec),
        "hgb_params": config.HGB_PARAMS,
        "selection": {"B2_quarter_auc_mean": qa_b2, "B3_quarter_auc_mean": qa_b3},
    }
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_JSON.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    _record_frozen_in_protocol(frozen)
    write_report("screening.md", _screening_text())
    _log(t0, f"frozen B4 on {base_name}; wrote screening.md")


def _screening_text() -> str:
    ladder = _load("screen_ladder")
    ablation = _load("screen_ablation")
    secondary = _load("screen_secondary")
    importance = _load("screen_importance")
    era = _load("screen_era")
    vix = _load("screen_vix")
    deciles = _load("screen_deciles", index_col=0)
    portfolio = _load("screen_portfolio", index_col=0)
    reliability = _load("screen_reliability", index_col=0)
    frozen = json.loads(FROZEN_JSON.read_text())
    return f"""
# Screening results (test years 2014-2023)

Walk-forward with one refit per year; every training label finished before the test year began. The target is `y_bottom10`: finishing in the worst 10% of the nowcast quarter.

## Model ladder

{md_table(ladder)}

The frozen model is **B4 built on {frozen["base"]}** (mean per-quarter AUC: B2 {frozen["selection"]["B2_quarter_auc_mean"]:.4f}, B3 {frozen["selection"]["B3_quarter_auc_mean"]:.4f}).

## Feature-group ablations (B3 minus one group)

{md_table(ablation, digits=4)}

## Permutation importance ({frozen["base"]}, test year {config.SCREEN_YEARS[-1]}, top 15)

AUC lost when one feature's values are shuffled within a {IMPORTANCE_SAMPLE:,}-row sample.

{md_table(importance.head(15), digits=4)}

## Secondary targets

{md_table(secondary)}

## Frozen model (B4) by era and VIX regime

{md_table(era)}

{md_table(vix)}

## Calibration (B4)

{md_table(reliability, index=True)}

## Outcomes by predicted-risk tenth (B4, averaged over quarters)

{md_table(deciles, index=True)}

## Random 20-stock portfolios (B4)

{md_table(portfolio, index=True, digits=4)}
"""


def _score_latest(df: pd.DataFrame, data: pd.DataFrame, spec: models.ModelSpec) -> tuple[int, pd.DataFrame]:
    counts = df[df["fresh_at_a"]].groupby("now_q").size()
    score_q = int(counts[counts >= LATEST_MIN_ROWS].index.max())
    model, iso = models.fit_model(spec, data[data["now_q"] < score_q], PRIMARY, score_q)
    rows = df[(df["now_q"] == score_q) & df["fresh_at_a"]].copy()
    rows["p"] = models.predict(model, iso, spec, rows)
    rows["risk_tenth"] = pd.qcut(rows["p"].rank(method="first"), 10, labels=False)
    out = pd.DataFrame(
        {
            "ticker": rows["ticker"],
            "timepoint_a": rows["timepoint_a"].dt.date,
            "p_bottom10": rows["p"],
            "risk_tenth": rows["risk_tenth"],
            "volatility_30d": rows["volatility_30d"],
            "market_cap_usd_bn": rows["market_cap"] / 1e9,
            "price": rows["price_as_traded"],
            "dist_52w_high_pct": rows["dist_52w_high_pct"],
            "realized_return_if_known": rows["forward_return"],
        }
    ).sort_values("p_bottom10", ascending=False)
    return score_q, out.reset_index(drop=True)


def _figures(screen_b4: pd.DataFrame, confirm_b4: pd.DataFrame, screen_b0: pd.DataFrame, confirm_b0: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    both = pd.concat([screen_b4, confirm_b4])
    base = pd.concat([screen_b0, confirm_b0])
    qa = metrics.per_quarter_auc(both)
    qa0 = metrics.per_quarter_auc(base).reindex(qa.index)
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(qa))
    ax.plot(x, qa.to_numpy(), marker="o", ms=3, label="B4 (frozen)")
    ax.plot(x, qa0.to_numpy(), lw=1, alpha=0.7, label="B0 (volatility only)")
    ax.axhline(0.75, color="grey", ls="--", lw=0.8)
    ax.axhline(0.65, color="grey", ls=":", lw=0.8)
    confirm_start = int(np.searchsorted(qa.index.to_numpy(), config.CONFIRM_YEARS[0] * 4))
    ax.axvspan(confirm_start - 0.5, len(qa) - 0.5, color="tab:green", alpha=0.08, label="confirmation")
    ticks = [i for i, q in enumerate(qa.index) if q % 4 == 0]
    ax.set_xticks(ticks, [config.quarter_label(qa.index[i]) for i in ticks], rotation=45, fontsize=8)
    ax.set_ylabel("AUC within quarter")
    ax.set_title("Out-of-sample AUC by nowcast quarter (target: worst 10% of the quarter)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "quarter_auc.png", dpi=130)
    plt.close(fig)

    rel = metrics.reliability_table(confirm_b4)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    top = max(rel["mean_predicted"].max(), rel["observed"].max()) * 1.1
    ax.plot([0, top], [0, top], color="grey", ls="--", lw=0.8)
    ax.plot(rel["mean_predicted"], rel["observed"], marker="o")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed share in worst 10%")
    ax.set_title("Calibration, confirmation 2024-2025")
    fig.tight_layout()
    fig.savefig(FIGURES / "reliability.png", dpi=130)
    plt.close(fig)

    dec = metrics.decile_table(confirm_b4)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(dec.index, dec["median_return"] * 100, color="tab:blue", alpha=0.7, label="median return (%)")
    ax1.set_xlabel("predicted-risk tenth (0 = safest)")
    ax1.set_ylabel("median quarterly return (%)")
    ax2 = ax1.twinx()
    ax2.plot(dec.index, dec["loss_25_or_worse"] * 100, color="tab:red", marker="o", label="chance of -25% or worse")
    ax2.set_ylabel("chance of a 25%+ loss (%)")
    ax1.set_xticks(dec.index)
    ax1.set_title("Outcomes by predicted risk, confirmation 2024-2025")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "deciles.png", dpi=130)
    plt.close(fig)

    draws = metrics.portfolio_draws(confirm_b4)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-0.4, 0.4, 81)
    for name, label in (("all", "whole universe"), ("ex_top2", "without riskiest two tenths")):
        ax.hist(draws[name].ravel(), bins=bins, alpha=0.5, density=True, label=label)
    ax.set_xlabel("20-stock equal-weight portfolio return over the quarter")
    ax.set_ylabel("density")
    ax.set_title("Random 20-stock portfolios, confirmation 2024-2025")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "portfolio.png", dpi=130)
    plt.close(fig)


def confirm(rerun: bool) -> None:
    if CONFIRMED_MARKER.exists() and not rerun:
        raise SystemExit(
            f"The confirmation window was already scored ({CONFIRMED_MARKER}). "
            "The protocol allows one scoring; pass --rerun only to regenerate the same report."
        )
    t0 = time.time()
    frozen = json.loads(FROZEN_JSON.read_text())
    spec_fields = dict(frozen["spec"])
    spec_fields["features"] = tuple(spec_fields["features"])
    spec = models.ModelSpec(**spec_fields)

    df = models.load_frame()
    data = models.modeling_rows(df, PRIMARY)
    specs = models.ladder()
    specs["B4"] = spec
    preds = {}
    for name in ("B0", "B1", "B2", "B3", "B4"):
        preds[name] = _run(specs[name], data, config.CONFIRM_YEARS, "confirm")
        _log(t0, f"{name}: confirmation mean quarter AUC {metrics.per_quarter_auc(preds[name]).mean():.4f}")

    b4 = preds["B4"]
    summary = metrics.classification_summary(b4)
    qa = metrics.per_quarter_auc(b4)
    mq = pd.read_parquet(config.MARKET_QUARTERS_PARQUET)
    crash = set(mq.loc[mq["crash_quarter"], "now_q"].astype(int))
    portfolio = metrics.portfolio_simulation(b4)
    gng = metrics.go_no_go(
        summary,
        qa,
        crash,
        portfolio,
        float(metrics.per_quarter_auc(preds["B2"]).mean()),
        float(metrics.per_quarter_auc(preds["B3"]).mean()),
    )
    verdict = "GO" if bool(gng["passed"].iloc[:4].all()) else "NO-GO"

    _save("confirm_ladder", _ladder_table(preds, specs))
    _save("confirm_quarter_auc", _quarter_auc_table(preds), index=True)
    _save("confirm_go_no_go", gng)
    _save("confirm_reliability", metrics.reliability_table(b4), index=True)
    _save("confirm_vix", metrics.breakdown(b4, "vix_regime"))
    _save("confirm_deciles", metrics.decile_table(b4), index=True)
    _save("confirm_portfolio", portfolio, index=True)

    score_q, latest = _score_latest(df, data, spec)
    _save("latest_scores", latest)
    _log(t0, f"scored {len(latest):,} names for {config.quarter_label(score_q)}")

    screen_b4 = pd.read_parquet(config.PREDICTIONS_DIR / f"screen_B4_{PRIMARY}.parquet")
    screen_b0 = pd.read_parquet(config.PREDICTIONS_DIR / f"screen_B0_{PRIMARY}.parquet")
    _figures(screen_b4, b4, screen_b0, preds["B0"])

    CONFIRMED_MARKER.write_text(
        json.dumps(
            {"scored_at": datetime.now().astimezone().isoformat(timespec="seconds"), "verdict": verdict},
            indent=2,
        ),
        encoding="utf-8",
    )
    write_report("summary.md", _summary_text(df, frozen, verdict, summary, score_q))
    _log(t0, f"verdict {verdict}; wrote summary.md")


def _summary_text(df: pd.DataFrame, frozen: dict, verdict: str, summary: dict, score_q: int) -> str:
    gng = _load("confirm_go_no_go")
    ladder_c = _load("confirm_ladder")
    ladder_s = _load("screen_ladder")
    qa = _load("confirm_quarter_auc", index_col=0)
    deciles = _load("confirm_deciles", index_col=0)
    portfolio = _load("confirm_portfolio", index_col=0)
    reliability = _load("confirm_reliability", index_col=0)
    vix = _load("confirm_vix")
    ablation = _load("screen_ablation")
    importance = _load("screen_importance")
    secondary = _load("screen_secondary")
    latest = _load("latest_scores")
    size_check = json.loads(config.SIZE_VALIDATION_JSON.read_text())

    status = df["label_status"].value_counts()
    stale_2022 = int(((df["now_q"].isin([8090, 8091])) & (df["label_status"] == "stale_at_a")).sum())
    dropped_stored = int(
        (df["stored_forward_return"].notna() & ~df["label_status"].isin(["ok", "ended_early"])).sum()
    )
    spread_cut = 1 - portfolio.loc["ex_top2", "spread_within_quarter"] / portfolio.loc["all", "spread_within_quarter"]
    growth = (portfolio.loc["ex_top2", "mean_log_growth"] - portfolio.loc["all", "mean_log_growth"]) * 100
    top, safe = deciles.loc[9], deciles.loc[0]
    show = latest.copy()
    cols = ["ticker", "p_bottom10", "volatility_30d", "market_cap_usd_bn", "price", "dist_52w_high_pct", "realized_return_if_known"]
    riskiest = show.head(15)[cols]
    safest = show.tail(15).iloc[::-1][cols]
    qa_b4 = qa["B4"]

    return f"""
# Landmine study: summary

**Verdict: {verdict}.** The frozen model (B4: gradient-boosted trees on {frozen["base"]}'s {len(frozen["spec"]["features"])} features, with isotonic calibration) was scored once on the sealed 2024-2025 window. Pooled AUC there was {summary["auc"]:.3f}. Its riskiest tenth of names landed in the quarter's worst 10% at a rate of {summary["top10_hit_rate"]:.1%}, against a 10% chance rate. Brier skill was {summary["brier_skill"]:+.3f}.

The score separates risk; it does not forecast return. In the confirmation window, the riskiest tenth had a median quarterly return of {top["median_return"]:+.1%}, a {top["loss_25_or_worse"]:.1%} chance of losing 25% or more, and a {top["gain_50_or_better"]:.1%} chance of gaining 50% or more. The safest tenth: median {safe["median_return"]:+.1%}, loss chance {safe["loss_25_or_worse"]:.1%}, gain chance {safe["gain_50_or_better"]:.1%}. Leaving the riskiest two tenths out of random 20-stock portfolios cut the spread between portfolios by {spread_cut:.0%} and changed mean log growth by {growth:+.2f} percentage points per quarter.

## Go/no-go (confirmation 2024-2025)

{md_table(gng)}

Go requires bars 1 to 4. Bar 5 decides only whether the size and liquidity features stay.

![Per-quarter AUC](figures/quarter_auc.png)

## What was tested

- **Rows:** one company and nowcast quarter each, with features as of TimePoint A (the filing date or the quarter start, whichever is later).
- **Target:** whether the return from A to the end of the nowcast quarter falls in the worst 10% of that quarter's names.
- **Protocol:** the target, model ladder, hyperparameters, and bars were fixed in [PROTOCOL.md](../../landmine/PROTOCOL.md) before any fit. Screening covered 2014-2023; 2024-2025 stayed sealed until the frozen model was recorded.

## Data fixes that changed the inputs

- **Labels rebuilt from bars:** the rebuild matches every usable stored `forward_return` exactly, but {dropped_stored:,} stored labels were dropped. {stale_2022:,} of them are the 2022Q3-Q4 rows whose "zero" return came from about 2,000 tickers having no bars from mid-June 2022. The rest sit on download holes, where the stored return was measured over a partial window. {int(status.get("ok", 0)) + int(status.get("ended_early", 0)):,} rows carry a usable label. See [label_audit.md](label_audit.md).
- **Split leak in the panel's valuation features:** Yahoo closes are split-adjusted to 2026, while EDGAR share counts are as reported. The panel's `book_to_market` and `earnings_yield` therefore carry information about future splits. Correcting it lowered `book_to_market`'s mean rank correlation with forward return from {size_check["ic_panel_mean"]:+.4f} to {size_check["ic_fixed_mean"]:+.4f}. The study uses the corrected values. See [size_features.md](size_features.md).
- **Size and liquidity features:** dollar volume, Amihud illiquidity, zero-volume days, split-corrected market cap, as-traded price, and turnover. The split correction reproduced 8 known mega-cap splits and 6 published market caps within 1%.

## Screening (2014-2023)

{md_table(ladder_s)}

Feature-group ablations (B3 minus one group):

{md_table(ablation, digits=4)}

Top 10 features by permutation importance (test year {config.SCREEN_YEARS[-1]}):

{md_table(importance.head(10), digits=4)}

Secondary targets, screening only:

{md_table(secondary)}

## Confirmation (2024-2025)

{md_table(ladder_c)}

Per-quarter AUC:

{md_table(qa, index=True)}

Lowest B4 quarter: {qa_b4.idxmin()} at {qa_b4.min():.3f}.

### Calibration

{md_table(reliability, index=True)}

![Calibration](figures/reliability.png)

### By VIX level at TimePoint A

{md_table(vix)}

### Outcomes by predicted-risk tenth

Each statistic is computed within a quarter, then averaged. Returns are clipped to -100% / +500%.

{md_table(deciles, index=True)}

![Deciles](figures/deciles.png)

### Random 20-stock portfolios

400 random portfolios per quarter, from the whole universe and from the universe minus the riskiest two tenths.

{md_table(portfolio, index=True, digits=4)}

![Portfolios](figures/portfolio.png)

## Latest quarter ({config.quarter_label(score_q)})

The frozen model, refit on every labeled quarter before {config.quarter_label(score_q)}, scored {len(latest):,} names. `realized_return_if_known` is filled only where that quarter's return has already finished in the bars dump.

Highest risk:

{md_table(riskiest)}

Lowest risk:

{md_table(safest)}

Full list: [tables/latest_scores.csv](tables/latest_scores.csv).

## Caveats

- **Delistings are mostly missing:** Yahoo has little history for delisted tickers, so the worst outcomes are under-represented. The score's behavior on bankruptcies and delistings is untested.
- **Universe change:** the panel covers about 1,300 names a year before 2019 and about 5,000 after. Most confirmation-window names are small and illiquid.
- **Not a return forecast:** the riskiest names have lottery-like payoffs (a negative median, a fat right tail). Avoiding them narrows outcomes; it is not shown to raise average return.
- **Overlapping, uneven horizons:** each row's horizon runs from its own TimePoint A to the quarter end, so horizons differ in length and overlap across companies. The portfolio simulation is a dispersion check, not a backtest with costs.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("screen", "confirm"), required=True)
    parser.add_argument("--rerun", action="store_true", help="regenerate an already-scored confirmation report")
    args = parser.parse_args()
    if args.stage == "screen":
        if CONFIRMED_MARKER.exists():
            raise SystemExit("Confirmation was already scored; re-screening would no longer be blind.")
        screen()
    else:
        confirm(args.rerun)


if __name__ == "__main__":
    main()
