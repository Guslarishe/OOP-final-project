"""Chain of Responsibility: каждая проверка данных — отдельный обработчик."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .data import Dataset


@dataclass
class ValidationResult:
    is_valid: bool
    message: str = ""


class DataValidationError(Exception):
    pass


class ValidationHandler(ABC):
    def __init__(self):
        self._next = None

    def set_next(self, handler: "ValidationHandler") -> "ValidationHandler":
        self._next = handler
        return handler

    def handle(self, data: Dataset) -> ValidationResult:
        result = self._validate(data)
        if not result.is_valid:
            return result
        if self._next:
            return self._next.handle(data)
        return ValidationResult(True)

    @abstractmethod
    def _validate(self, data: Dataset) -> ValidationResult: ...


class ShapeCheck(ValidationHandler):
    def _validate(self, data):
        if not isinstance(data.X, np.ndarray) or data.X.ndim != 2 or data.X.size == 0:
            return ValidationResult(False, "X must be a non-empty 2D array")
        if len(data.X) != len(data.y):
            return ValidationResult(False, "X and y have different lengths")
        return ValidationResult(True)


class MissingValuesCheck(ValidationHandler):
    def _validate(self, data):
        if np.isnan(data.X).any():
            return ValidationResult(False, "X has missing values")
        return ValidationResult(True)


class TargetCheck(ValidationHandler):
    def _validate(self, data):
        if len(np.unique(data.y)) < 2:
            return ValidationResult(False, "y must contain at least 2 classes")
        return ValidationResult(True)


class ClassBalanceCheck(ValidationHandler):
    """Для стратифицированного split нужно минимум 2 объекта на класс."""

    def __init__(self, min_per_class: int = 2):
        super().__init__()
        self._min = min_per_class

    def _validate(self, data):
        _, counts = np.unique(data.y, return_counts=True)
        if counts.min() < self._min:
            return ValidationResult(False, f"class with < {self._min} samples")
        return ValidationResult(True)


def build_default_chain() -> ValidationHandler:
    head = ShapeCheck()
    head.set_next(MissingValuesCheck()).set_next(TargetCheck()).set_next(ClassBalanceCheck())
    return head
