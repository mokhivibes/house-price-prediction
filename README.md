# House Price Prediction

Predicting house sale prices in Ames, Iowa with scikit-learn, XGBoost, LightGBM and CatBoost: a full pipeline from data exploration to a final model evaluated on a held-out test set.

**Try the model:** [live price estimator](https://mokhivibes.github.io/mokhichekhra-portfolio/house-price.html#estimate) on my portfolio. Enter ten details about a house and the saved CatBoost model estimates its sale price in your browser.

## Problem

One row represents one house that was sold in Ames, Iowa. The columns are the features that describe it, such as `YearBuilt` and `GrLivArea`. The target is `SalePrice`, which is a continuous number, so this is a regression problem.

## Data

- Source: Ames Housing, downloaded with `fetch_openml(name="house_prices")`
- Size: 1,460 houses and 81 columns
- Saved locally as `data/ames_housing.csv`

## Metric

The main metric is **MAE** (mean absolute error): the average size of the model's mistakes in dollars. It is easy to explain to anyone, for example "the model is off by about $18,000 on average" (an illustrative figure, not a result). I also report **RMSE**, which punishes large mistakes more heavily, and **R²**, which shows how much of the price variation the model explains.

## Plan

1. Explore and split the data
2. Build a cleaning pipeline (imputer, scaler, encoder)
3. Baseline model, then compare several models with cross-validation
4. Tune, try boosting libraries and stacking
5. Evaluate once on the test set, explain the results, build a demo

## Results

### Final model (test set)

The final model is CatBoost with default settings. The test set (292 houses) was scored once, after all choices were made (see `09_final_models.ipynb`):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| CatBoost (final) | $15,022 | $24,407 | 0.922 |
| Linear Regression (baseline) | $17,826 | $27,946 | 0.898 |

### First model comparison (cross-validation, untuned)

These scores are 5-fold cross-validation on the cleaned training set (1,166 houses), before any tuning and before the boosting libraries and stacking were tried. Tuning and the final comparison are in `07_tuning.ipynb`, `08_boosting.ipynb` and `09_final_models.ipynb`.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Gradient Boosting | $15,863 | $24,563 | 0.898 |
| Linear Regression (baseline) | $17,207 | $25,396 | 0.890 |
| Random Forest | $17,507 | $27,526 | 0.872 |
| KNN | $21,561 | $35,085 | 0.793 |
| Decision Tree | $26,597 | $40,250 | 0.722 |

Gradient Boosting leads, but only by about 8% of MAE over the baseline, so the top three are close. The cleaning decisions behind these numbers, and the experiments that justify them, are in `03_eda.ipynb` and `05_cleaning_evidence.ipynb`. The comparison is in `06_model_comparison.ipynb`.

## Live demo

The [price estimator](https://mokhivibes.github.io/mokhichekhra-portfolio/house-price.html#estimate) runs the saved model (`models/house_price_catboost.joblib`) in the browser, so it needs no server. The model's preprocessing and its 1,000 trees are exported to JSON, and the export is checked against the Python pipeline: on all 292 test houses the browser prices are within $0.01 of `model.predict`. As in the Streamlit app, visitors set the ten most important inputs and the other 67 stay at a typical training house (`app/defaults.json`).

The Streamlit app (`streamlit run app/streamlit_app.py`) offers the same inputs locally, plus the model-quality charts.

Status: the final model is trained, evaluated and available to try online.

