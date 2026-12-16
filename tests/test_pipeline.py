import numpy as np

from ml_pipeline.config import ExperimentConfig
from ml_pipeline.data import Dataset, load_dataset
from ml_pipeline.pipeline import run_experiment, split_and_scale


def cfg(tmp_path, **kw):
    return ExperimentConfig(output_path=str(tmp_path / "r.json"), **kw)


def test_scaler_fitted_only_on_train():
    data = load_dataset()
    config = ExperimentConfig()
    X_train, X_test, *_rest, scaler = split_and_scale(data, config)
    # statistics scaler = statistics train, а не всего датасета
    assert np.allclose(scaler.mean_, scaler.inverse_transform(X_train).mean(axis=0))
    assert not np.allclose(scaler.mean_, data.X.mean(axis=0))
    # train после scaling центрирован, test — нет
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-9)
    assert not np.allclose(X_test.mean(axis=0), 0, atol=1e-9)


def test_run_is_reproducible(tmp_path):
    a = run_experiment(cfg(tmp_path))
    b = run_experiment(cfg(tmp_path))
    assert a["score"] == b["score"]
    assert a["status"] == "completed"


def test_report_contains_required_fields(tmp_path):
    r = run_experiment(cfg(tmp_path, model="decision_tree", metric="f1"))
    for key in ("config", "model", "metric", "score", "status"):
        assert key in r
    assert (tmp_path / "r.json").exists()


def test_invalid_data_gives_failed_status(tmp_path):
    bad = Dataset(X=np.full((10, 2), np.nan), y=np.array([0, 1] * 5))
    r = run_experiment(cfg(tmp_path), data=bad)
    assert r["status"] == "failed" and "missing" in r["error"]


def test_unknown_model_gives_failed_status(tmp_path):
    r = run_experiment(cfg(tmp_path, model="nope"))
    assert r["status"] == "failed"
