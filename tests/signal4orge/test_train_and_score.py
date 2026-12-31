import json

import numpy as np
import pandas as pd
import pytest

import signal4orge.model.spec as spec
import signal4orge.pipeline.predict_pipeline as predict_mod
import signal4orge.stages.model_trainer as trainer_mod
from signal4orge.data.frame import goldmine_spec
from signal4orge.model.spec import feature_columns, fit_model, flag_goldmine, predict, quarter_index
from signal4orge.pipeline.predict_pipeline import PredictPipeline
from signal4orge.pipeline.train_pipeline import TrainPipeline
from signal4orge.registry import ModelRegistry
from signal4orge.serialization import load_object
from signal4orge.stages.model_trainer import completed_split

SECTOR_COLUMNS = ["sector_Unknown"]
LIVE_NOWCAST = "2026Q4"
LIVE_POST = "2026Q3"


def _frame(per_quarter: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    features = list(feature_columns(True))
    parts = []
    first = quarter_index("2024Q1")
    last = quarter_index(LIVE_NOWCAST)
    for quarter_id in range(first, last + 1):
        draws = rng.normal(size=(per_quarter, len(features)))
        part = pd.DataFrame(draws, columns=features)
        part["now_q"] = quarter_id
        part["now_year"] = quarter_id // 4
        part["cik"] = [f"{quarter_id}-{i}" for i in range(per_quarter)]
        part["ticker"] = [f"T{quarter_id}{i:02d}" for i in range(per_quarter)]
        part["eligible"] = True
        part["y_goldmine"] = (draws[:, 0] > np.quantile(draws[:, 0], 0.9)).astype(float)
        part["forward_return"] = draws[:, 0]
        part["fresh_at_a"] = True
        part["sector_Unknown"] = 1.0
        part["exchange"] = "NYSE"
        part["market_cap"] = 3_000_000_000.0
        part["timepoint_a"] = pd.Timestamp("2026-10-15")
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    live = frame["now_q"] == last
    frame.loc[live, "forward_return"] = pd.NA
    frame.loc[live, "y_goldmine"] = pd.NA
    stale = frame.index[live][-10:]
    frame.loc[stale, "fresh_at_a"] = False
    frame.loc[stale, "ticker"] = [f"STALE{i:02d}" for i in range(10)]
    otc = frame.index[live][0]
    frame.loc[otc, "exchange"] = "OTC"
    frame.loc[otc, "ticker"] = "OTCNAME"
    return frame


def _prepared(frame: pd.DataFrame):
    features = feature_columns(True)
    spec_obj = goldmine_spec(features, SECTOR_COLUMNS)
    labeled = frame.loc[frame["y_goldmine"].notna()].copy()
    return labeled, spec_obj, SECTOR_COLUMNS, features


def _use_small_logit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        spec,
        "LOGIT_PARAMS",
        {**spec.LOGIT_PARAMS, "max_iter": 400},
    )


def _patch_frame(monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame) -> None:
    prepared = _prepared(frame)
    monkeypatch.setattr(trainer_mod, "prepare_training_frame", lambda: prepared)

    def live_rows(_post_quarter, **_kwargs):
        ready = frame.loc[(frame["now_q"] == quarter_index(LIVE_NOWCAST)) & frame["fresh_at_a"]].copy()
        return ready.drop(columns=["exchange"])

    listings = frame.loc[frame["now_q"] == quarter_index(LIVE_NOWCAST), ["ticker", "exchange"]].drop_duplicates("ticker")
    monkeypatch.setattr(predict_mod, "load_live_features", live_rows)
    monkeypatch.setattr(predict_mod, "add_sector", lambda rows, columns: (rows, list(columns)))
    monkeypatch.setattr("signal4orge.universe.load_listings", lambda: listings)


def test_holdout_is_the_newest_labeled_quarter_with_a_return():
    frame = _frame()
    labeled = frame.loc[frame["y_goldmine"].notna()]
    train, holdout, holdout_q = completed_split(labeled)
    assert holdout_q == quarter_index("2026Q3")
    assert int(train["now_q"].max()) == quarter_index("2026Q2")
    assert not (train["now_q"] == quarter_index(LIVE_NOWCAST)).any()
    assert not (holdout["now_q"] == quarter_index(LIVE_NOWCAST)).any()


def test_first_promotion_writes_the_champion_and_a_worse_one_does_not_replace_it(tmp_path, monkeypatch):
    _use_small_logit(monkeypatch)
    _patch_frame(monkeypatch, _frame())
    seen: dict[str, object] = {"fits": []}
    real_fit = trainer_mod.fit_model

    def spy(model_spec, train, target, test_start_q):
        seen["fits"].append(int(train["now_q"].max()))
        seen["includes_live_nowcast"] = bool((train["now_q"] == quarter_index(LIVE_NOWCAST)).any())
        return real_fit(model_spec, train, target, test_start_q)

    monkeypatch.setattr(trainer_mod, "fit_model", spy)
    pipeline = TrainPipeline(tmp_path / "challenger", tmp_path / "champion")
    pipeline.run()

    assert seen["fits"] == [quarter_index("2026Q2"), quarter_index("2026Q3")]
    assert seen["includes_live_nowcast"] is False
    record_path = tmp_path / "champion" / "record.json"
    model_path = tmp_path / "champion" / "model.joblib"
    assert record_path.is_file()
    assert model_path.is_file()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["train_through_quarter"] == "2026Q3"
    assert "auc" in record and "flag_hit" in record and "median_gap" in record
    artifact = load_object(model_path)
    assert artifact["record"]["train_through_quarter"] == "2026Q3"
    assert artifact["record"]["holdout_quarter"] == "2026Q3"
    original = model_path.read_bytes()

    replaced = ModelRegistry(tmp_path / "champion").promote_if_clears(
        "2026Q3",
        tmp_path / "challenger" / "2026Q3.joblib",
        record["auc"] - 0.01,
        record["flag_hit"] - 0.01,
        record["median_gap"] - 0.01,
    )
    assert replaced is False
    assert model_path.read_bytes() == original
    assert json.loads(record_path.read_text(encoding="utf-8"))["promoted_time"] == record["promoted_time"]


def test_score_loads_the_champion_and_does_not_refit(tmp_path, monkeypatch):
    _use_small_logit(monkeypatch)
    frame = _frame()
    _patch_frame(monkeypatch, frame)
    TrainPipeline(tmp_path / "challenger", tmp_path / "champion").run()

    def fail_fit(*_args, **_kwargs):
        raise AssertionError("score refit the model")

    monkeypatch.setattr(spec, "fit_model", fail_fit)
    monkeypatch.setattr(trainer_mod, "fit_model", fail_fit)
    PredictPipeline(tmp_path / "champion", tmp_path / "scores").run(LIVE_POST)

    ranking = pd.read_csv(tmp_path / "scores" / "2026Q4.csv")
    log = pd.read_parquet(tmp_path / "scores" / "2026Q4.parquet")
    fresh = frame[
        (frame["now_q"] == quarter_index(LIVE_NOWCAST)) & frame["fresh_at_a"] & (frame["exchange"] == "NYSE")
    ]
    assert len(ranking) == len(fresh)
    assert ranking["score"].is_monotonic_decreasing
    assert list(ranking["rank"]) == list(range(1, len(ranking) + 1))
    assert not ranking["ticker"].str.startswith("STALE").any()
    assert "OTCNAME" not in set(ranking["ticker"])
    expected = flag_goldmine(ranking["score"])
    assert ranking["goldmine_flag"].tolist() == expected.tolist()
    assert ranking["goldmine_flag"].mean() == pytest.approx(0.1, abs=0.05)
    assert ranking.iloc[0]["goldmine_flag"]
    assert log["forward_return"].isna().all()
    assert log["model_version"].eq("logit-l1-2026Q3").all()
    assert set(log.columns) >= {
        "ticker",
        "quarter",
        "timepoint_a",
        "score",
        "rank",
        "goldmine_flag",
        "score_band",
        "feature_snapshot",
        "model_version",
        "as_of",
        "forward_return",
    }
    snapshot = json.loads(log["feature_snapshot"].iloc[0])
    assert set(snapshot) == set(feature_columns(True)) | set(SECTOR_COLUMNS)
    first_flags = dict(zip(log["ticker"], log["goldmine_flag"], strict=True))

    extra = frame.loc[frame["ticker"].str.startswith("STALE")].head(1).copy()
    extra["fresh_at_a"] = True
    extra["ticker"] = "NEWNAME"
    extra["exchange"] = "NYSE"

    def live_with_new(_post_quarter, **_kwargs):
        ready = frame.loc[(frame["now_q"] == quarter_index(LIVE_NOWCAST)) & frame["fresh_at_a"]].copy()
        return pd.concat([ready, extra], ignore_index=True).drop(columns=["exchange"])

    listings = pd.concat(
        [
            frame.loc[frame["now_q"] == quarter_index(LIVE_NOWCAST), ["ticker", "exchange"]],
            pd.DataFrame([{"ticker": "NEWNAME", "exchange": "NYSE"}]),
        ],
        ignore_index=True,
    ).drop_duplicates("ticker")
    monkeypatch.setattr(predict_mod, "load_live_features", live_with_new)
    monkeypatch.setattr("signal4orge.universe.load_listings", lambda: listings)
    PredictPipeline(tmp_path / "champion", tmp_path / "scores").run(LIVE_POST)
    updated = pd.read_parquet(tmp_path / "scores" / "2026Q4.parquet")
    assert "NEWNAME" in set(updated["ticker"])
    assert len(updated) == len(fresh) + 1
    assert list(updated["rank"]) == list(range(1, len(updated) + 1))
    recomputed = flag_goldmine(updated["score"])
    assert updated["goldmine_flag"].tolist() == recomputed.tolist()
    assert first_flags


def test_clip_bounds_and_medians_are_fit_on_training_rows_only():
    rng = np.random.default_rng(1)
    features = list(feature_columns(True)) + SECTOR_COLUMNS
    spec_obj = goldmine_spec(feature_columns(True), SECTOR_COLUMNS)
    train = pd.DataFrame(rng.normal(size=(80, len(features))), columns=features)
    train["y_goldmine"] = (train[features[0]] > 0).astype(int)
    test = pd.DataFrame(rng.normal(loc=8.0, scale=3.0, size=(40, len(features))), columns=features)
    test.iloc[0, 0] = np.nan

    model = fit_model(spec_obj, train, "y_goldmine")
    prep = model.named_steps["prep"]
    train_x = train[features].to_numpy(dtype=float)
    expected_lo = np.nanpercentile(train_x, 1, axis=0)
    expected_hi = np.nanpercentile(train_x, 99, axis=0)
    clipped = np.clip(train_x, expected_lo, expected_hi)
    expected_median = np.nanmedian(clipped, axis=0)
    assert np.allclose(prep.lo_, expected_lo)
    assert np.allclose(prep.hi_, expected_hi)
    assert np.allclose(prep.median_, expected_median)

    combined = pd.concat([train[features], test[features]], ignore_index=True).to_numpy(dtype=float)
    combined_lo = np.nanpercentile(combined, 1, axis=0)
    assert not np.allclose(prep.lo_, combined_lo)

    before = (prep.lo_.copy(), prep.median_.copy(), prep.mean_.copy())
    scores = predict(model, spec_obj, test)
    assert scores.shape == (len(test),)
    assert np.allclose(prep.lo_, before[0])
    assert np.allclose(prep.median_, before[1])
    assert np.allclose(prep.mean_, before[2])


def test_commands_dispatch_train_and_score(monkeypatch):
    calls: list[object] = []

    class Train:
        def run(self) -> None:
            calls.append("train")

    class Score:
        def run(self, quarter: str) -> None:
            calls.append(("score", quarter))

    monkeypatch.setattr("signal4orge.pipeline.train_pipeline.TrainPipeline", Train)
    monkeypatch.setattr("signal4orge.pipeline.predict_pipeline.PredictPipeline", Score)
    from signal4orge import main

    main(["train"])
    main(["score", "--quarter", "2026Q3"])
    assert calls == ["train", ("score", "2026Q3")]
