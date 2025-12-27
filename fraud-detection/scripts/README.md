# Scripts

- `preprocess_data.py` – Reads raw datasets, cleans, engineers features, and writes to `data/processed/`.
- `train_models.py` – Trains baseline Logistic Regression and Random Forest/XGBoost, saves metrics/models.
- `explain_models.py` – Generates SHAP summary and example force plots from trained models.

Run examples:

```bash
python fraud-detection/scripts/preprocess_data.py
python fraud-detection/scripts/train_models.py
python fraud-detection/scripts/explain_models.py
```
