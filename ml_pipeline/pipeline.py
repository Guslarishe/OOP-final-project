import json
import time
from dataclasses import asdict
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import ExperimentConfig
from .data import Dataset, load_dataset
from .metrics import create_evaluator
from .models import ModelFactory
from .validation import build_default_chain


def split_and_scale(data: Dataset, config: ExperimentConfig):
    """Разделяет данные и обучает scaler ТОЛЬКО на train."""
    X_train, X_test, y_train, y_test = train_test_split(
        data.X,
        data.y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=data.y,
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test, scaler


def run_experiment(config: ExperimentConfig, data: Dataset | None = None) -> dict:
    start = time.perf_counter()
    report = {
        "config": asdict(config),
        "model": config.model,
        "metric": config.metric,
        "score": None,
        "status": "failed",
        "error": None,
    }
    try:
        # Неизвестные модель/метрика отсекаем до тяжёлой работы
        model = ModelFactory.create(config.model, random_state=config.random_state)
        evaluator = create_evaluator(config.metric)

        data = data if data is not None else load_dataset(config.dataset)

        result = build_default_chain().handle(data)
        if not result.is_valid:
            raise ValueError(f"Data validation failed: {result.message}")

        X_train, X_test, y_train, y_test, _ = split_and_scale(data, config)
        model.fit(X_train, y_train)
        report["score"] = round(evaluator.evaluate(y_test, model.predict(X_test)), 4)
        report["status"] = "completed"
    except ValueError as exc:
        report["error"] = str(exc)

    report["duration_seconds"] = round(time.perf_counter() - start, 3)

    out = Path(config.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report
