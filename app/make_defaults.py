"""Compute default input values for the Streamlit app and save them to defaults.json.

Run once from anywhere:  python app/make_defaults.py

The defaults come from the TRAINING houses only, recreated exactly as in the
notebooks, so no information from the test set leaks into the app.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "ames_housing.csv"
OUT_PATH = Path(__file__).resolve().parent / "defaults.json"

# Columns the model never sees
DROPPED = ["SalePrice", "Id", "GarageYrBlt", "PoolArea"]

# The ~10 inputs shown in the sidebar
SHOWN = ["OverallQual", "GrLivArea", "BsmtFinSF1", "1stFlrSF", "TotalBsmtSF",
         "LotArea", "OverallCond", "YearBuilt", "GarageCars", "Neighborhood"]

# Recreate the training set exactly as in the notebooks
df = pd.read_csv(DATA_PATH)
train_df, _ = train_test_split(df, test_size=0.2, random_state=42)
train_df = train_df.drop(index=[523, 1298])
X_train = train_df.drop(columns=DROPPED)

defaults = {}
for col in X_train.columns:
    if col == "MSSubClass":
        # Numeric codes, but the pipeline treats it as a category,
        # so use the most common code (a median could be a code that doesn't exist)
        defaults[col] = int(X_train[col].mode()[0])
    elif pd.api.types.is_numeric_dtype(X_train[col]):
        defaults[col] = float(X_train[col].median())
    else:
        # Count blanks too: if most houses have no pool, the default is "no pool".
        # A blank is saved as null in JSON.
        top = X_train[col].value_counts(dropna=False).index[0]
        defaults[col] = None if pd.isna(top) else str(top)

# Input ranges for the numeric inputs shown, from training houses only.
# min/max bound the inputs; the 1st-99th percentile range is used for the
# what-if chart so a few huge lots don't squash the curve.
ranges = {col: {"min": float(X_train[col].min()),
                "max": float(X_train[col].max()),
                "p01": float(X_train[col].quantile(0.01)),
                "p99": float(X_train[col].quantile(0.99))}
          for col in SHOWN if col != "Neighborhood"}

neighborhoods = sorted(X_train["Neighborhood"].dropna().unique().tolist())

with open(OUT_PATH, "w") as f:
    json.dump({"columns": X_train.columns.tolist(),
               "defaults": defaults,
               "ranges": ranges,
               "neighborhoods": neighborhoods}, f, indent=2)

print(f"Saved {len(defaults)} defaults to {OUT_PATH}")
