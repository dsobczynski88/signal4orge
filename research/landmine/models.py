"""The study frame and the B0-B4 model ladder, all with settings fixed by the protocol."""

import json
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from research.landmine import config
from research.landmine.splits import walk_forward

SPLIT_DEPENDENT_SIZE_FEATURES = ("log_market_cap", "log_price", "price_under_5", "turnover_60d")
TARGETS = ("y_bottom10", "y_loss25", "y_excess_loss25")


def size_features_in_use() -> tuple[str, ...]:
    """All size features if the split correction validated, else only the split-invariant ones."""
    validated = json.loads(config.SIZE_VALIDATION_JSON.read_text())["split_correction_validated"]
    if validated:
        return config.SIZE_FEATURES
    return tuple(f for f in config.SIZE_FEATURES if f not in SPLIT_DEPENDENT_SIZE_FEATURES)


def load_frame() -> pd.DataFrame:
    """Every panel row with its rebuilt label, panel features, and size features.

    When the split correction validated, ``book_to_market`` and ``earnings_yield`` are
    replaced by the split-corrected values and the panel originals are kept with a
    ``_panel`` suffix.
    """
    labels = pd.read_parquet(config.LABELS_PARQUET)
    panel = pd.read_parquet(
        config.PANEL_PARQUET, columns=["cik", "now_q", "filing_form", *config.PANEL_FEATURES]
    )
    size = pd.read_parquet(config.SIZE_PARQUET)
    df = labels.merge(panel, on=["cik", "now_q"], how="left").merge(
        size, on=["cik", "now_q"], how="left"
    )
    validated = json.loads(config.SIZE_VALIDATION_JSON.read_text())["split_correction_validated"]
    if validated:
        for col in ("book_to_market", "earnings_yield"):
            df[f"{col}_panel"] = df[col]
            df[col] = df[f"{col}_fixed"]
    df["timepoint_a"] = pd.to_datetime(df["timepoint_a"])
    df["date_a"] = pd.to_datetime(df["date_a"])
    df["fresh_at_a"] = (df["timepoint_a"] - df["date_a"]) <= pd.Timedelta(days=config.STALE_DAYS)
    df["era"] = np.where(df["now_year"] <= 2018, "2010-2018", "2019+")
    df["vix_regime"] = pd.cut(
        df["vix_level"], bins=[0, 15, 25, np.inf], labels=["VIX<15", "VIX 15-25", "VIX>25"], right=False
    ).astype(str)
    df["r_clipped"] = df["forward_return"].clip(*config.RETURN_CLIP)
    return df


class ClipImputeScale(BaseEstimator, TransformerMixin):
    """Clip at the training 1st/99th percentiles, fill with the training median, standardize.

    With ``missing_flags`` the output also carries one 0/1 column per input saying the
    value was missing.
    """

    def __init__(self, missing_flags: bool = True) -> None:
        self.missing_flags = missing_flags

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(x, 1, axis=0)
        self.hi_ = np.nanpercentile(x, 99, axis=0)
        clipped = np.clip(x, self.lo_, self.hi_)
        self.median_ = np.nanmedian(clipped, axis=0)
        filled = np.where(np.isnan(clipped), self.median_, clipped)
        self.mean_ = filled.mean(axis=0)
        self.std_ = filled.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        x = np.asarray(X, dtype=float)
        missing = np.isnan(x)
        clipped = np.clip(x, self.lo_, self.hi_)
        filled = np.where(missing, self.median_, clipped)
        scaled = (filled - self.mean_) / self.std_
        if self.missing_flags:
            return np.hstack([scaled, missing.astype(float)])
        return scaled


@dataclass(frozen=True)
class ModelSpec:
    name: str
    features: tuple[str, ...]
    kind: str
    calibrated: bool = False
    missing_flags: bool = True

    def with_name(self, name: str) -> "ModelSpec":
        return replace(self, name=name)


def ladder() -> dict[str, ModelSpec]:
    """B0-B3. B4 is built by ``calibrated_spec`` from whichever of B2 and B3 wins screening."""
    panel = tuple(config.PANEL_FEATURES)
    return {
        "B0": ModelSpec("B0", ("volatility_30d",), "logit", missing_flags=False),
        "B1": ModelSpec("B1", tuple(config.RISK_FEATURES), "logit"),
        "B2": ModelSpec("B2", panel, "hgb"),
        "B3": ModelSpec("B3", panel + size_features_in_use(), "hgb"),
    }


def calibrated_spec(base: ModelSpec) -> ModelSpec:
    return replace(base, name="B4", calibrated=True)


def make_estimator(spec: ModelSpec):
    if spec.kind == "logit":
        return Pipeline(
            [
                ("prep", ClipImputeScale(missing_flags=spec.missing_flags)),
                ("logit", LogisticRegression(max_iter=1000, C=1.0)),
            ]
        )
    if spec.kind == "hgb":
        return HistGradientBoostingClassifier(**config.HGB_PARAMS)
    raise ValueError(f"unknown model kind {spec.kind}")


def _fit(spec: ModelSpec, frame: pd.DataFrame, target: str):
    est = make_estimator(spec)
    est.fit(frame[list(spec.features)], frame[target].astype(int))
    return est


def _proba(est, spec: ModelSpec, frame: pd.DataFrame) -> np.ndarray:
    return est.predict_proba(frame[list(spec.features)])[:, 1]


def fit_model(spec: ModelSpec, train: pd.DataFrame, target: str, test_start_q: int):
    """Fit ``spec`` on ``train``. A calibrated spec returns ``(model, isotonic)``.

    The isotonic map is fitted on the last ``CALIBRATION_QUARTERS`` training quarters,
    predicted by a model fit only on the quarters before them. The returned model is
    then refit on all of ``train``.
    """
    model = _fit(spec, train, target)
    if not spec.calibrated:
        return model, None
    calib_mask = train["now_q"] >= test_start_q - config.CALIBRATION_QUARTERS
    early = _fit(spec, train[~calib_mask], target)
    raw = _proba(early, spec, train[calib_mask])
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(raw, train.loc[calib_mask, target].astype(int))
    return model, iso


def predict(model, iso, spec: ModelSpec, frame: pd.DataFrame) -> np.ndarray:
    p = _proba(model, spec, frame)
    return iso.predict(p) if iso is not None else p


def walk_forward_predict(
    spec: ModelSpec, data: pd.DataFrame, years: tuple[int, ...], target: str = "y_bottom10"
) -> pd.DataFrame:
    """Out-of-sample predictions for every test year, one refit per year.

    ``data`` must hold only rows with a non-null ``target``. The output keeps the keys,
    the target, returns, and grouping columns, plus ``p`` and ``base_rate`` (the training
    share of positives, the reference forecast for the Brier skill score).
    """
    data = data.reset_index(drop=True)
    keep = [
        "cik", "ticker", "now_q", "now_year", "era", "vix_regime", "forward_return",
        "r_clipped", target,
    ]
    out = []
    for fold in walk_forward(data["now_q"], years):
        train = data.iloc[fold.train_idx]
        test = data.iloc[fold.test_idx]
        if len(test) == 0:
            continue
        model, iso = fit_model(spec, train, target, fold.test_start_q)
        pred = test[keep].copy()
        pred["p"] = predict(model, iso, spec, test)
        pred["base_rate"] = float(train[target].mean())
        pred["test_year"] = fold.test_year
        pred["model"] = spec.name
        out.append(pred)
    result = pd.concat(out, ignore_index=True)
    return result.rename(columns={target: "y"})


def modeling_rows(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Eligible rows with a value for ``target``, from the first training year on."""
    mask = df["eligible"] & df[target].notna() & (df["now_year"] >= config.FIRST_TRAIN_YEAR)
    return df[mask].reset_index(drop=True)
