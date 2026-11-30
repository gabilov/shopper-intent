"""Load data, build models and evaluate them.

Used by both train.py and notebooks/analysis.ipynb.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "online_shoppers_intention.csv"
SEED = 42

# Counts and times: skewed, so log-transform before scaling.
SKEWED = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "PageValues",
]
RATES = ["BounceRates", "ExitRates", "SpecialDay"]
# Stored as numbers, but they are IDs (browser 2 is not "more" than browser 1).
CATEGORICAL = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
BINARY = ["Weekend"]
TARGET = "Revenue"


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Weekend"] = df["Weekend"].astype(int)
    df[TARGET] = df[TARGET].astype(int)
    return df


def split(df: pd.DataFrame, test_size=0.2):
    """Stratified split keeps the 15.5% buyer rate the same in train and test."""
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def preprocessor(drop: list[str] | None = None) -> ColumnTransformer:
    drop = set(drop or [])
    keep = lambda cols: [c for c in cols if c not in drop]  # noqa: E731
    return ColumnTransformer(
        [
            ("skewed", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", StandardScaler())]),
             keep(SKEWED)),
            ("rates", StandardScaler(), keep(RATES)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), keep(CATEGORICAL)),
            ("bin", "passthrough", keep(BINARY)),
        ]
    )


def models(drop: list[str] | None = None) -> dict[str, Pipeline]:
    """Four models, from 'always guess no' to random forest.

    class_weight="balanced" tells each model that missing a buyer matters as
    much as the 5x more common non-buyers.
    """
    return {
        "Baseline (always 'no')": Pipeline(
            [("prep", preprocessor(drop)), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "Logistic regression": Pipeline(
            [("prep", preprocessor(drop)),
             ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]
        ),
        "Decision tree": Pipeline(
            [("prep", preprocessor(drop)),
             ("clf", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED))]
        ),
        "Random forest": Pipeline(
            [("prep", preprocessor(drop)),
             ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            class_weight="balanced", random_state=SEED, n_jobs=-1))]
        ),
    }


def evaluate(model, X_test, y_test, threshold=0.5) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "pr_auc": average_precision_score(y_test, proba),
    }


def feature_names(model: Pipeline) -> list[str]:
    return [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
