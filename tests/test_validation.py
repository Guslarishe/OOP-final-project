import numpy as np

from ml_pipeline.data import Dataset, load_dataset
from ml_pipeline.validation import (
    MissingValuesCheck,
    ValidationHandler,
    ValidationResult,
    build_default_chain,
)


def test_iris_is_valid():
    assert build_default_chain().handle(load_dataset()).is_valid


def test_missing_values_rejected():
    data = load_dataset()
    data.X[0, 0] = np.nan
    result = build_default_chain().handle(data)
    assert not result.is_valid and "missing" in result.message


def test_length_mismatch_rejected():
    data = Dataset(X=np.zeros((5, 2)), y=np.array([0, 1, 0]))
    assert not build_default_chain().handle(data).is_valid


def test_single_class_rejected():
    data = Dataset(X=np.zeros((6, 2)), y=np.zeros(6, dtype=int))
    assert "2 classes" in build_default_chain().handle(data).message


def test_tiny_class_rejected():
    data = Dataset(X=np.zeros((5, 2)), y=np.array([0, 0, 0, 0, 1]))
    assert not build_default_chain().handle(data).is_valid


def test_chain_stops_at_first_failure():
    """Первая сработавшая проверка прерывает цепочку."""
    calls = []

    class Spy(ValidationHandler):
        def _validate(self, data):
            calls.append("spy")
            return ValidationResult(True)

    head = MissingValuesCheck()
    head.set_next(Spy())
    data = load_dataset()
    data.X[0, 0] = np.nan
    head.handle(data)
    assert calls == []


def test_new_check_added_without_changing_others():
    class AlwaysFail(ValidationHandler):
        def _validate(self, data):
            return ValidationResult(False, "custom")

    head = build_default_chain()
    node = head
    while node._next:
        node = node._next
    node.set_next(AlwaysFail())
    assert head.handle(load_dataset()).message == "custom"
