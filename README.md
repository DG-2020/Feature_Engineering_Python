# 🏦 Bank Churn: 14 Raw Columns In, 11 Model-Ready Features Out

> **Better models start before the first `.fit()`.**
> This notebook takes 10,000 bank customer records and prepares them to answer one question: **who is likely to leave?**

## The transformation

| | Before | After |
|:---|:---|:---|
| **Shape** | 10,000 rows × 14 columns | 10,000 rows × 12 columns (11 features + target) |
| **Identifiers** | `RowNumber`, `CustomerId`, `Surname` | Removed |
| **Sensitive attribute** | `Gender` | Removed from model inputs |
| **Customer loyalty** | Hidden across `Tenure` and `Age` | `Loyalty = Tenure / Age` |
| **Geography** | Text: France, Spain, Germany | `Geography_Germany`, `Geography_Spain` |

**Target:** `Exited` (1 = left, 0 = stayed), a binary classification problem. This notebook covers feature engineering only; no model is trained yet.

## Three decisions worth a look

1. **Cut the noise.** Row numbers, customer IDs and surnames identify a record. They say nothing useful about behaviour.
2. **Keep gender out of the inputs.** Offers and incentives shouldn't depend on it. Dropping the column is a first step, not a fairness guarantee, because other features can act as proxies.
3. **Create a new signal.** `Loyalty` is the share of a customer's life spent with the bank. The hypothesis: the higher it is, the lower the churn risk. Modelling has to test that.

## The whole pipeline in one chain

```python
import pandas as pd

df_churn: pd.DataFrame = pd.read_csv("Churn_Modelling.csv")

df_model: pd.DataFrame = (
    df_churn
    .drop(columns=["RowNumber", "CustomerId", "Surname", "Gender"])
    .assign(Loyalty=lambda d: d["Tenure"] / d["Age"])
    .pipe(pd.get_dummies, columns=["Geography"], drop_first=True)
)
```

`drop_first=True` makes France the baseline: a customer with `False` in both geography columns is from France.

## Run it

```bash
pip install pandas numpy jupyter
jupyter notebook Feature_Engineering_Python.ipynb
```

Place `Churn_Modelling.csv` in the same folder as the notebook.

## Next steps

- Stratified train/test split, with any scaler fitted on the training data only
- Logistic regression baseline (check VIF, since `Loyalty` is built from `Tenure` and `Age`), then tree ensembles
- Evaluate with ROC-AUC, the precision-recall curve, F1 and Cohen's kappa
- Compare results across gender as a fairness check

## Credits

A learning project based on course material that uses the PACE framework (Plan, Analyze, Construct, Execute).
