import numpy as np
import pytest

from ml_pipeline.config import ExperimentConfig
from ml_pipeline.metrics import Evaluator, create_evaluator
from ml_pipeline.models import ModelFactory


def test_factory_creates_known_models():
    for name in ("logistic_regression", "decision_tree", "random_forest"):
        assert hasattr(ModelFactory.create(name, random_state=0), "fit")


def test_factory_unknown_model():
    with pytest.raises(ValueError):
        ModelFactory.create("magic")


def test_factory_register_new_model():
    class Dummy:
        def __init__(self, **kwargs): ...

    ModelFactory.register("dummy", Dummy)
    assert isinstance(ModelFactory.create("dummy", random_state=1), Dummy)
    ModelFactory._models.pop("dummy")


def test_metrics_values():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    assert create_evaluator("accuracy").evaluate(y_true, y_pred) == 0.75
    assert 0 < create_evaluator("f1").evaluate(y_true, y_pred) < 1


def test_new_strategy_works_with_evaluator_unchanged():
    class AlwaysOne:
        def calculate(self, y_true, y_pred):
            return 1.0

    assert Evaluator(AlwaysOne()).evaluate([0], [1]) == 1.0


def test_unknown_metric():
    with pytest.raises(ValueError):
        create_evaluator("nope")


def test_config_validation():
    with pytest.raises(ValueError):
        ExperimentConfig(test_size=1.5)
