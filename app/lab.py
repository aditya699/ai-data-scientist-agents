"""Runs one experiment: build the features, train on the past, score on the months after it."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import CONFIG
from app.features import MAX_FEATURES, BadFeature, Features

# The settings an agent may choose, with the lowest and highest value allowed.
MODELS = {
    "logistic": {"alpha": (0.01, 1000.0)},
    "boosting": {
        "learning_rate": (0.01, 0.3),
        "max_iter": (50, 400),
        "max_leaf_nodes": (4, 63),
        "min_samples_leaf": (10, 500),
        "l2_regularization": (0.0, 50.0),
    },
    "forest": {"max_depth": (3, 16), "min_samples_leaf": (5, 200)},
}


@dataclass
class Result:
    caught: float  # the score: average over the validation periods
    periods: list[float]
    auc: float
    average_precision: float
    flags: list[np.ndarray]  # per period, for the late orders only: was it in the riskiest 10%?
    importance: dict[str, float]


class Lab:
    def __init__(self, orders: pd.DataFrame):
        self.orders = orders.reset_index(drop=True)
        self.features = Features(orders)

    def run(self, spec: dict) -> Result:
        check(spec)
        table = self.features.table(spec["features"])
        flags, aucs, precisions, importance = [], [], [], {}
        for period in CONFIG["validate"]:
            model, rows, risk = self._fit(spec, table, period)
            late = self.orders.late.to_numpy()[rows]
            flags.append(riskiest(risk)[late == 1])
            aucs.append(roc_auc_score(late, risk))
            precisions.append(average_precision_score(late, risk))
        # What does the last period lose when one feature is shuffled?
        shuffle = np.random.default_rng(0).permutation(len(rows))
        for name in table:
            mixed = table.iloc[rows].copy()
            mixed[name] = mixed[name].to_numpy()[shuffle]
            hit = riskiest(model.predict_proba(mixed)[:, 1])[late == 1].mean()
            importance[name] = round(float(flags[-1].mean() - hit), 4)
        periods = [float(f.mean()) for f in flags]
        return Result(
            caught=float(np.mean(periods)),
            periods=periods,
            auc=float(np.mean(aucs)),
            average_precision=float(np.mean(precisions)),
            flags=flags,
            importance=importance,
        )

    def final_test(self, spec: dict) -> np.ndarray:
        """Only the loop calls this, once, when all experiments are over."""
        _, rows, risk = self._fit(spec, self.features.table(spec["features"]), CONFIG["final_test"])
        return riskiest(risk)[self.orders.late.to_numpy()[rows] == 1]

    def _fit(self, spec: dict, table: pd.DataFrame, period: list) -> tuple:
        start, end = (pd.Timestamp(day) for day in period)
        # An order placed before `start` whose outcome came later cannot be used for training yet.
        past = np.flatnonzero(self.orders.known_at < start)
        bought = self.orders.purchased_at
        rows = np.flatnonzero((bought >= start) & (bought < end))
        model = make_model(spec["model"], table)
        model.fit(table.iloc[past], self.orders.late.to_numpy()[past])
        return model, rows, model.predict_proba(table.iloc[rows])[:, 1]


def make_model(model: dict, table: pd.DataFrame):
    kind, params = model["kind"], model.get("params") or {}
    text = [c for c in table if table[c].dtype == object]
    numbers = [c for c in table if c not in text]
    one_hot = OneHotEncoder(max_categories=30, handle_unknown="infrequent_if_exist")
    one_hot.set_params(sparse_output=False)
    if kind == "boosting":  # handles missing numbers itself
        fill = "passthrough"
        learner = HistGradientBoostingClassifier(random_state=0, early_stopping=False, **params)
    else:
        fill = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler())
        if kind == "logistic":
            learner = LogisticRegression(max_iter=1000, **params)
        else:
            learner = RandomForestClassifier(100, random_state=0, n_jobs=-1, **params)
    return make_pipeline(make_column_transformer((one_hot, text), (fill, numbers)), learner)


def riskiest(risk: np.ndarray) -> np.ndarray:
    """True for the riskiest 10% of orders. Equal risks are broken at random, not by date."""
    chosen = np.zeros(len(risk), dtype=bool)
    order = np.lexsort((np.random.default_rng(0).random(len(risk)), -risk))
    chosen[order[: round(len(risk) * CONFIG["flag_share"])]] = True
    return chosen


def compare(new: list[np.ndarray], old: list[np.ndarray]) -> dict:
    """Is the new model better, or lucky? Both saw the same late orders, so resample those."""
    rng = np.random.default_rng(0)
    gains = np.zeros(2000)
    for a, b in zip(new, old, strict=True):
        change = a.astype(float) - b
        gains += rng.choice(change, (2000, len(change))).mean(axis=1) / len(new)
    better = [float(a.mean() - b.mean()) for a, b in zip(new, old, strict=True)]
    return {
        "gain": float(np.mean(better)),
        "low": float(np.quantile(gains, 0.025)),
        "high": float(np.quantile(gains, 0.975)),
        "sure": float((gains > 0).mean()),
        "periods_better": sum(g > 0 for g in better),
    }


def check(spec: dict) -> None:
    names = [f.get("name") for f in spec["features"]]
    if not 1 <= len(names) <= MAX_FEATURES or len(set(names)) != len(names):
        raise BadFeature(f"Use 1 to {MAX_FEATURES} features, each with its own name")
    model = spec["model"]
    allowed = MODELS.get(model.get("kind"))
    if allowed is None:
        raise BadFeature(f"model kind must be one of {', '.join(MODELS)}")
    for name, value in (model.get("params") or {}).items():
        if name not in allowed:
            raise BadFeature(f"{model['kind']} has no setting '{name}'. Use: {', '.join(allowed)}")
        low, high = allowed[name]
        if type(value) not in (int, float) or not low <= value <= high:
            raise BadFeature(f"{name} must be between {low} and {high}")
        if isinstance(low, int) and not isinstance(value, int):
            raise BadFeature(f"{name} must be a whole number")
