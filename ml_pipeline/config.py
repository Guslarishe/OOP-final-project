from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    """Конфигурация эксперимента. Валидируется при создании."""

    dataset: str = "iris"
    model: str = "logistic_regression"
    metric: str = "accuracy"
    test_size: float = 0.2
    random_state: int = 42
    output_path: str = "results/report.json"

    def __post_init__(self):
        if not 0 < self.test_size < 1:
            raise ValueError(f"test_size must be in (0, 1), got {self.test_size}")
        if self.dataset != "iris":
            raise ValueError(f"Unknown dataset: {self.dataset}")
