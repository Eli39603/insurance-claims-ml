# Predicting Car Insurance Claim Costs

[גרסה בעברית](README_he.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eli39603/insurance-claims-ml/blob/eliran-model/notebook.ipynb)

Machine Learning final project.

The model predicts `annual_claim_cost`: the total cost of claims (in ILS) that a driver will cause the insurance company in the next policy year. The company can use this prediction to decide whether to insure a driver.

The model uses **only fields that are known before the policy is signed**. Fields that are known only after a claim (data leakage) are removed.

## Model

- **Input:** one row per driver per policy year (raw `dataset_class.csv` format).
- **Target:** `annual_claim_cost` (0 if there was no claim).
- **Preprocessing:** `prepare_data(df)` cleans the data and builds the engineered features. Imputation, scaling and encoding are inside a scikit-learn `Pipeline`, so they are fit only on the training fold in cross validation.
- **Models:**
  - Elastic Net (linear), with `alpha` and `l1_ratio` tuned in cross validation. This model is saved as `model.pkl`.
  - Random Forest.
- **Evaluation:** 10-fold cross validation. Metrics: RMSE, MAE, R² (mean and standard deviation over the folds).
- **Analysis:** data exploration, age strategy, complexity curve, error analysis and fairness analysis. See `notebook.ipynb`, and the project report (`report.pdf`, submitted separately).

## Results

10-fold cross validation (ILS for RMSE and MAE). Pooled RMSE is the RMSE over all 45,000 out-of-fold predictions; the other columns are mean ± standard deviation over the 10 folds.

| Model | RMSE pooled | RMSE | MAE | R² |
|---|---|---|---|---|
| Baseline (mean) | 7,552 | 7,538 ± 479 | 4,196 ± 95 | 0.000 |
| **Elastic Net** (`model.pkl`) | **6,480** | 6,471 ± 359 | 3,433 ± 76 | 0.262 ± 0.020 |
| Random Forest | 6,489 | 6,478 ± 402 | 3,433 ± 86 | 0.261 ± 0.014 |

The two models are almost tied; the Elastic Net was chosen because its RMSE (the competition metric) is lower.

## Repository files

| File | Content |
|---|---|
| `notebook.ipynb` | Full code: `prepare_data`, training, evaluation, error analysis and fairness analysis |
| `notebook_he.ipynb` | The same notebook with explanations in Hebrew |
| `README_he.md` | This README in Hebrew |
| `model.pkl` | Trained Elastic Net model (opens with `pickle.load` or `joblib.load`) |
| `report.pdf` | Project report (submitted separately, not in this repository) |
| `src/prepare.py` | The same `prepare_data` as in the notebook, ready to import |
| `requirements.txt` | Python libraries and versions |

## How to run

1. Install Python 3.11 or later (the pinned library versions need it; tested with 3.11.4).
2. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. The data is in `data/dataset_class.csv` (the notebook reads it from there, or from GitHub when run in Colab).
4. Open `notebook.ipynb` (in Jupyter or with the Colab badge above).
5. Run all cells from top to bottom. The code uses `random_state=42` for reproducible results.

## Predict on new data

```python
import pandas as pd
import joblib
from src.prepare import prepare_data

model = joblib.load("model.pkl")
df_test = pd.read_csv("test.csv")   # same structure as dataset_class.csv, without the target column
X = prepare_data(df_test)
y_pred = model.predict(X)
```

## Authors

- Eliran Levi
- Mali Bigel
