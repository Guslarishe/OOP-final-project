"""Factory Method: создание модели по имени из конфигурации."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


class ModelFactory:
    _models = {
        "logistic_regression": LogisticRegression,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
    }

    @classmethod
    def register(cls, name: str, model_class) -> None:
        cls._models[name] = model_class

    @classmethod
    def create(cls, model_type: str, **kwargs):
        model_class = cls._models.get(model_type)
        if model_class is None:
            raise ValueError(f"Unknown model: {model_type}. Available: {sorted(cls._models)}")
        return model_class(**kwargs)
