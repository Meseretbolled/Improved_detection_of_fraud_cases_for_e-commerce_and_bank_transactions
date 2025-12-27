import os
import sys

# Ensure project root (fraud-detection) is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import src.data_processing as dp
import src.modeling as mdl
import src.explainability as exp


def test_imports():
    assert hasattr(dp, "load_fraud_data")
    assert hasattr(mdl, "train_logistic_regression")
    assert hasattr(exp, "shap_summary")
