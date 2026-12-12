import json

import numpy as np
import pandas as pd
import pytest

import signal4orge.model.spec as spec
import signal4orge.pipeline.predict_pipeline as predict_mod
import signal4orge.stages.model_trainer as trainer_mod
from signal4orge.model.spec import SCORE_QUARTER, feature_columns, flag_riskiest_fifth, quarter_index
from signal4orge.pipeline.predict_pipeline import PredictPipeline
from signal4orge.pipeline.train_pipeline import TrainPipeline
from signal4orge.registry import ModelRegistry
from signal4orge.stages.model_trainer import completed_split


def _frame(per_quarter: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    features = list(feature_columns(True))
    parts = []
    first = quarter_index("2024Q1")
    last = quarter_index(SCORE_QUARTER)
    for quarter_id in range(first, last + 1):
        draws = rng.normal(size=(per_quarter, len(features)))
        part = pd.DataFrame(draws, columns=features)
        part["now_q"] = quarter_id
        part["cik"] = [f"{quarter_id}-{i}" for i in range(per_quarter)]
        part["ticker"] = [f"T{quarter_id}{i:02d}" for i in range(per_quarter)]
        part["eligible"] = True
        part["y_bottom10"] = (draws[:, 0] > np.quantile(draws[:, 0], 0.8)).astype(float)
        part["forward_return"] = -draws[:, 0]
        part["fresh_at_a"] = True
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    stale = frame.index[frame["now_q"] == last][-10:]
    frame.loc[stale, "fresh_at_a"] = False
    frame.loc[stale, "ticker"] = [f"STALE{i:02d}" for i in range(10)]
    return frame


def _use_small_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        spec,
        "HGB_PARAMS",
        {**spec.HGB_PARAMS, "max_iter": 8, "min_samples_leaf": 5},
    )


def _patch_frame(monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame) -> None:
    monkeypatch.setattr(trainer_mod, "load_frame", lambda: frame)
    monkeypatch.setattr(trainer_mod, "split_correction_validated", lambda: True)
    monkeypatch.setattr(predict_mod, "load_frame", lambda: frame)


def test_holdout_is_the_newest_labeled_quarter_before_the_score_quarter():
    frame = _frame()
    train, holdout, holdout_q = completed_split(frame)
    assert holdout_q == quarter_index("2026Q2")
    assert int(train["now_q"].max()) == quarter_index("2026Q1")
    assert not (train["now_q"] == quarter_index(SCORE_QUARTER)).any()
    assert not (holdout["now_q"] == quarter_index(SCORE_QUARTER)).any()


def test_first_promotion_writes_the_champion_and_a_worse_one_does_not_replace_it(tmp_path, monkeypatch):
    _use_small_tree(monkeypatch)
    _patch_frame(monkeypatch, _frame())
    seen: dict[str, object] = {}
    real_fit = trainer_mod.fit_model

    def spy(model_spec, train, target, test_start_q):
        seen["max_q"] = int(train["now_q"].max())
        seen["includes_score_quarter"] = bool((train["now_q"] == quarter_index(SCORE_QUARTER)).any())
        return real_fit(model_spec, train, target, test_start_q)

    monkeypatch.setattr(trainer_mod, "fit_model", spy)
    pipeline = TrainPipeline(tmp_path / "challenger", tmp_path / "champion")
    pipeline.run()

    assert seen["max_q"] == quarter_index("2026Q1")
    assert seen["includes_score_quarter"] is False
    record_path = tmp_path / "champion" / "record.json"
    model_path = tmp_path / "champion" / "model.joblib"
    assert record_path.is_file()
    assert model_path.is_file()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["train_through_quarter"] == "2026Q1"
    original = model_path.read_bytes()

    replaced = ModelRegistry(tmp_path / "champion").promote_if_clears(
        "2026Q1",
        tmp_path / "challenger" / "2026Q1.joblib",
        record["rank_correlation"] - 0.01,
        record["precision"] - 0.01,
        record["median_gap"] - 0.01,
    )
    assert replaced is False
    assert model_path.read_bytes() == original
    assert json.loads(record_path.read_text(encoding="utf-8"))["promoted_time"] == record["promoted_time"]


def test_score_loads_the_champion_and_does_not_refit(tmp_path, monkeypatch):
    _use_small_tree(monkeypatch)
    frame = _frame()
    _patch_frame(monkeypatch, frame)
    TrainPipeline(tmp_path / "challenger", tmp_path / "champion").run()

    def fail_fit(*_args, **_kwargs):
        raise AssertionError("score refit the model")

    monkeypatch.setattr(spec, "fit_model", fail_fit)
    monkeypatch.setattr(trainer_mod, "fit_model", fail_fit)
    PredictPipeline(tmp_path / "champion", tmp_path / "scores").run()

    ranking = pd.read_csv(tmp_path / "scores" / "2026Q3.csv")
    log = pd.read_parquet(tmp_path / "scores" / "2026Q3.parquet")
    fresh = frame[(frame["now_q"] == quarter_index(SCORE_QUARTER)) & frame["fresh_at_a"]]
    assert len(ranking) == len(fresh)
    assert ranking["score"].is_monotonic_decreasing
    assert list(ranking["rank"]) == list(range(1, len(ranking) + 1))
    assert not ranking["ticker"].str.startswith("STALE").any()
    expected = flag_riskiest_fifth(ranking["score"])
    assert ranking["weak_flag"].tolist() == expected.tolist()
    assert ranking["weak_flag"].mean() == pytest.approx(0.2, abs=0.05)
    assert ranking.iloc[0]["weak_flag"]
    assert log["forward_return"].isna().all()
    assert log["actual_weak"].isna().all()
    assert log["model_version"].eq("B4-2026Q1").all()
    snapshot = json.loads(log["feature_snapshot"].iloc[0])
    assert set(snapshot) == set(feature_columns(True))


def test_commands_dispatch_train_and_score(monkeypatch):
    calls: list[str] = []

    class Train:
        def run(self) -> None:
            calls.append("train")

    class Score:
        def run(self) -> None:
            calls.append("score")

    monkeypatch.setattr("signal4orge.pipeline.train_pipeline.TrainPipeline", Train)
    monkeypatch.setattr("signal4orge.pipeline.predict_pipeline.PredictPipeline", Score)
    from signal4orge import main

    main(["train"])
    main(["score"])
    assert calls == ["train", "score"]
