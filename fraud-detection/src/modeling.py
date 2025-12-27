import numpy as np
from typing import Dict, List, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold


def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, n_estimators: int = 300, max_depth: int = None, random_state: int = 42):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> Dict[str, object]:
    y_pred = model.predict(X_test)
    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_test)

    metrics = {
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    if y_proba is not None:
        metrics["auc_pr"] = average_precision_score(y_test, y_proba)
    else:
        metrics["auc_pr"] = None
    return metrics


def cross_validate(model_factory, X, y, k: int = 5, random_state: int = 42) -> Dict[str, float]:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    f1s: List[float] = []
    aucprs: List[float] = []

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model = model_factory()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        f1s.append(f1_score(y_test, y_pred, zero_division=0))
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
            aucprs.append(average_precision_score(y_test, y_proba))
        elif hasattr(model, "decision_function"):
            y_proba = model.decision_function(X_test)
            aucprs.append(average_precision_score(y_test, y_proba))

    return {
        "f1_mean": float(np.mean(f1s)) if f1s else 0.0,
        "f1_std": float(np.std(f1s)) if f1s else 0.0,
        "auc_pr_mean": float(np.mean(aucprs)) if aucprs else 0.0,
        "auc_pr_std": float(np.std(aucprs)) if aucprs else 0.0,
    }
