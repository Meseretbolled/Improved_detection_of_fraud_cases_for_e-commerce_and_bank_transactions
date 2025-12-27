# Fraud Detection for E-commerce and Banking

This repository implements an end-to-end workflow for improved detection of fraud in e-commerce transactions and bank credit card transactions. It includes data preprocessing, geolocation/IP integration, feature engineering, model training and evaluation (with imbalanced-data techniques), and SHAP-based explainability.

## Structure

- `.vscode/` – editor settings
- `.github/workflows/` – CI to run unit tests
- `data/` – raw and processed datasets (ignored in git)
- `notebooks/` – EDA, feature engineering, modeling, SHAP
- `src/` – reusable Python modules
- `tests/` – basic tests for import sanity
- `models/` – saved model artifacts
- `scripts/` – runnable scripts for preprocessing, training, explainability

## Setup

1. Create/activate a Python environment (3.10+ recommended).
2. Install dependencies:

```bash
pip install -r fraud-detection/requirements.txt
```

## Data
Place the datasets under `fraud-detection/data/raw/`:
- `Fraud_Data.csv`
- `IpAddress_to_Country.csv`
- `creditcard.csv`

## Notebooks
Open notebooks in `fraud-detection/notebooks/` to walk through:
- EDA for each dataset
- Feature engineering (time, velocity, IP-to-country)
- Modeling with Logistic Regression and Random Forest/XGBoost
- SHAP explainability (summary and force plots)

## Scripts
- `scripts/preprocess_data.py` – generate processed datasets
- `scripts/train_models.py` – train baseline and ensemble models
- `scripts/explain_models.py` – generate SHAP outputs

## CI
GitHub Actions run `pytest` on pushes and pull requests.

## Notes
- Class imbalance is handled using class-weighted models and SMOTE/undersampling for training splits only.
- Primary evaluation: AUC-PR, F1-score, and confusion matrix.
