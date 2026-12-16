from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_iris


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray


def load_dataset(name: str = "iris") -> Dataset:
    if name != "iris":
        raise ValueError(f"Unknown dataset: {name}")
    raw = load_iris()
    return Dataset(X=raw.data.astype(float), y=raw.target)
