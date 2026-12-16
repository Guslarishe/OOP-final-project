import argparse
import json
import sys

from .config import ExperimentConfig
from .pipeline import run_experiment


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Учебный ML-пайплайн (Iris)")
    p.add_argument("--model", default="logistic_regression")
    p.add_argument("--metric", default="accuracy")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--output", default="results/report.json")
    a = p.parse_args(argv)

    config = ExperimentConfig(
        model=a.model,
        metric=a.metric,
        test_size=a.test_size,
        random_state=a.random_state,
        output_path=a.output,
    )
    report = run_experiment(config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
