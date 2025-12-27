import shap
import numpy as np
from typing import Dict, Any


def feature_importance(model) -> Dict[str, float]:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        return {str(i): float(v) for i, v in enumerate(importances)}
    return {}


def shap_summary(model, X_train):
    explainer = None
    if hasattr(model, "predict_proba"):
        try:
            explainer = shap.Explainer(model, X_train)
        except Exception:
            explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_train)
    return shap_values


def shap_force_examples(shap_values, X, indices):
    outputs = []
    for idx in indices:
        if idx < 0 or idx >= X.shape[0]:
            continue
        outputs.append({"index": int(idx), "values_shape": list(np.array(shap_values.values).shape)})
    return outputs
