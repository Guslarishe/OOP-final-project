"""Strategy: метрика — взаимозаменяемый алгоритм."""
from typing import Protocol

from sklearn.metrics import accuracy_score, f1_score, precision_score


class MetricStrategy(Protocol):
    def calculate(self, y_true, y_pred) -> float: ...


class AccuracyStrategy:
    def calculate(self, y_true, y_pred) -> float:
        return float(accuracy_score(y_true, y_pred))


class F1Strategy:
    def calculate(self, y_true, y_pred) -> float:
        return float(f1_score(y_true, y_pred, average="macro"))


class PrecisionStrategy:
    def calculate(self, y_true, y_pred) -> float:
        return float(precision_score(y_true, y_pred, average="macro", zero_division=0))


METRICS = {
    "accuracy": AccuracyStrategy,
    "f1": F1Strategy,
    "precision": PrecisionStrategy,
}


class Evaluator:
    def __init__(self, strategy: MetricStrategy):
        self._strategy = strategy

    def evaluate(self, y_true, y_pred) -> float:
        return self._strategy.calculate(y_true, y_pred)


def create_evaluator(metric: str) -> Evaluator:
    if metric not in METRICS:
        raise ValueError(f"Unknown metric: {metric}. Available: {sorted(METRICS)}")
    return Evaluator(METRICS[metric]())
