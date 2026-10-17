"""House price predictor for Ames, Iowa.

Run from anywhere:  streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Build every path from this file's location so the app works from any folder
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_PATH = ROOT / "models" / "house_price_catboost.joblib"
DEFAULTS_PATH = APP_DIR / "defaults.json"  # made by app/make_defaults.py

# Chart colors that match the wine theme in .streamlit/config.toml
CREAM = "#F3E3DC"   # text
ROSE = "#B5546F"    # ordinary bars and lines
GOLD = "#D8B99A"    # highlighted bars, hover border
WINE = "#4A0F26"    # hover box background

# Permutation importance on the test set: increase in MAE ($) when a column is shuffled
IMPORTANCE = [
    ("OverallQual", 11163, "Overall material and finish quality (1-10)"),
    ("GrLivArea", 8154, "Living area above ground (sq ft)"),
    ("BsmtFinSF1", 1985, "Finished basement area (sq ft)"),
    ("1stFlrSF", 1813, "First floor area (sq ft)"),
    ("TotalBsmtSF", 1453, "Total basement area (sq ft)"),
    ("LotArea", 1371, "Lot size (sq ft)"),
    ("OverallCond", 1323, "Overall condition (1-9)"),
    ("YearBuilt", 1191, "Year the house was built"),
    ("GarageCars", 1100, "Garage size in cars"),
    ("BsmtQual", 847, "Basement height/quality rating"),
]

# 5-fold cross-validation on the training set: (model, mean MAE $, fold-to-fold spread $)
CV_RESULTS = [
    ("CatBoost", 14438, 854),
    ("LightGBM", 14699, 893),
    ("XGBoost", 14781, 328),
    ("Gradient Boosting", 15227, 780),
    ("Random Forest", 16583, 1416),
    ("Linear Regression", 17207, 613),
]

# Plain-language labels for the inputs shown in the sidebar
LABELS = {
    "OverallQual": "Overall quality (1-10)",
    "OverallCond": "Overall condition (1-9)",
    "GrLivArea": "Living area above ground (sq ft)",
    "1stFlrSF": "First floor area (sq ft)",
    "TotalBsmtSF": "Total basement area (sq ft)",
    "BsmtFinSF1": "Finished basement area (sq ft)",
    "LotArea": "Lot size (sq ft)",
    "YearBuilt": "Year built",
    "GarageCars": "Garage size (cars)",
    "Neighborhood": "Neighborhood",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_defaults():
    with open(DEFAULTS_PATH) as f:
        return json.load(f)


def make_rows(inputs, info, n=1):
    """Build a DataFrame with all 77 columns the model expects.

    Columns not shown in the sidebar get their training default.
    A null default means "feature does not exist" (e.g. no pool); it becomes
    NaN, which the pipeline turns into the string "None".
    """
    row = {col: (np.nan if val is None else val) for col, val in info["defaults"].items()}
    row.update(inputs)
    return pd.DataFrame([row] * n, columns=info["columns"])


def style(fig, height):
    """Shared look: transparent background, cream text, wine hover box with gold border."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=CREAM, size=14),
        margin=dict(l=10, r=10, t=10, b=10),
        hoverlabel=dict(bgcolor=WINE, bordercolor=GOLD, font=dict(color=CREAM, size=14),
                        align="left"),
        showlegend=False,
    )
    # Faint grid lines so they don't compete with the data;
    # automargin grows the margins so axis labels and titles are never cut off
    fig.update_xaxes(gridcolor="rgba(243,227,220,0.12)", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="rgba(243,227,220,0.12)", zeroline=False, automargin=True)
    return fig


def show(fig):
    # theme=None keeps our own colors instead of Streamlit's default chart theme
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


st.set_page_config(page_title="Ames House Price Predictor", page_icon="🏠", layout="wide")

model = load_model()
info = load_defaults()
defaults, ranges = info["defaults"], info["ranges"]

st.title("🏠 Ames House Price Predictor")
st.write("Estimate the sale price of a house in Ames, Iowa from its main features.")

# ---------------------------------------------------------------- 1. Inputs
st.sidebar.header("House details")
st.sidebar.caption("Every other feature is set to a typical training house.")

inputs = {}


def slider(col):
    """Integer slider for scores, years and counts."""
    r = ranges[col]
    return st.sidebar.slider(LABELS[col], int(r["min"]), int(r["max"]), int(defaults[col]))


def area(col):
    """Number box for areas, limited to the range seen in training."""
    r = ranges[col]
    return st.sidebar.number_input(LABELS[col], int(r["min"]), int(r["max"]),
                                   int(defaults[col]), step=10)


inputs["Neighborhood"] = st.sidebar.selectbox(
    LABELS["Neighborhood"], info["neighborhoods"],
    index=info["neighborhoods"].index(defaults["Neighborhood"]))
inputs["OverallQual"] = slider("OverallQual")
inputs["OverallCond"] = slider("OverallCond")
inputs["YearBuilt"] = slider("YearBuilt")
inputs["GrLivArea"] = area("GrLivArea")
inputs["1stFlrSF"] = area("1stFlrSF")
inputs["TotalBsmtSF"] = area("TotalBsmtSF")
inputs["BsmtFinSF1"] = area("BsmtFinSF1")
inputs["LotArea"] = area("LotArea")
inputs["GarageCars"] = slider("GarageCars")

# Gentle checks for combinations that can't happen in a real house
if inputs["1stFlrSF"] > inputs["GrLivArea"]:
    st.sidebar.warning("First floor area is larger than the total living area.")
if inputs["BsmtFinSF1"] > inputs["TotalBsmtSF"]:
    st.sidebar.warning("Finished basement area is larger than the total basement area.")

# ---------------------------------------------------------------- 2. Prediction
st.header("Predicted price")
price = model.predict(make_rows(inputs, info))[0]
st.metric("Estimated sale price", f"${price:,.0f}")
st.write("On houses it had never seen, the model's predictions were off by about "
         "**$15,000** on average. That is a typical error, not a guarantee: "
         "some houses will be off by more.")

# ---------------------------------------------------------------- 3. What-if
st.header("What-if")
st.write("Change one feature while keeping everything else as in the sidebar, "
         "and see how the predicted price moves.")

# Show friendly labels in the dropdown, then map the choice back to the column name
label_to_col = {LABELS[c]: c for c in inputs if c != "Neighborhood"}
choice = st.selectbox("Feature to vary", list(label_to_col),
                      index=list(label_to_col).index(LABELS["GrLivArea"]))
feature = label_to_col[choice]

# Vary over the range covering 98% of training houses (1st to 99th percentile)
r = ranges[feature]
values = np.unique(np.linspace(r["p01"], r["p99"], 50).round())
rows = make_rows(inputs, info, n=len(values))
rows[feature] = values
prices = model.predict(rows)

fig = go.Figure(go.Scatter(
    x=values, y=prices, mode="lines",
    line=dict(color=ROSE, width=3),
    hovertemplate=f"{LABELS[feature]}: %{{x:,.0f}}<br>Predicted price: $%{{y:,.0f}}<extra></extra>",
))
# Dotted gold line marks the value currently set in the sidebar
fig.add_vline(x=inputs[feature], line=dict(color=GOLD, dash="dot"),
              annotation_text="your house", annotation_font_color=GOLD)
fig.update_xaxes(title=LABELS[feature])
fig.update_yaxes(title="Predicted price", tickprefix="$", tickformat=",.0f")
show(style(fig, height=380))
st.caption("This shows **what the model associates with price**, not what causes it. "
           "Changing one feature in real life often changes others too.")

# ---------------------------------------------------------------- 4. Model quality
st.header("Model quality")
st.write("Measured once on a held-out test set of houses the model never saw during "
         "training, compared with a simple Linear Regression baseline. "
         "Lower MAE and RMSE are better; R² closer to 1 is better.")

c1, c2, c3 = st.columns(3)
c1.metric("MAE (average error)", "$15,022", "-$2,804 vs baseline", delta_color="inverse")
c2.metric("RMSE (penalises big misses)", "$24,407", "-$3,539 vs baseline", delta_color="inverse")
c3.metric("R² (share of price variation explained)", "0.922", "+0.024 vs baseline")

st.table(pd.DataFrame(
    {"MAE": ["$15,022", "$17,826"], "RMSE": ["$24,407", "$27,946"], "R²": ["0.922", "0.898"]},
    index=["CatBoost (this app)", "Linear Regression baseline"]))

st.subheader("How the candidate models compared")
st.write("Average error (MAE) in 5-fold cross-validation on the training set. "
         "The thin lines show how much the error varied from fold to fold.")

# Reverse so the best model sits at the top of the horizontal chart
names, maes, spreads = zip(*reversed(CV_RESULTS))
fig = go.Figure(go.Bar(
    x=maes, y=names, orientation="h",
    marker_color=ROSE,
    error_x=dict(type="data", array=spreads, color=CREAM, thickness=1.5, width=6),
    text=[f"${m:,} ± ${s:,}" for m, s in zip(maes, spreads)],
    textposition="inside", insidetextanchor="start", textfont_color=CREAM,
    customdata=spreads,
    hovertemplate="<b>%{y}</b><br>MAE: $%{x:,.0f}<br>Spread: ± $%{customdata:,.0f}<extra></extra>",
))
fig.update_xaxes(title="Average error (MAE)", tickprefix="$", tickformat=",.0f")
show(style(fig, height=360))
st.caption("The top three are effectively tied, because their gaps are smaller than the spread.")

st.subheader("Which features the model relies on most")
st.write("Permutation importance on the test set: how much the average error grows "
         "when one column is shuffled. The two biggest are in gold.")

# Reverse so the most important feature sits at the top
cols, gains, descs = zip(*reversed(IMPORTANCE))
top_two = sorted(gains)[-2:]
fig = go.Figure(go.Bar(
    x=gains, y=cols, orientation="h",
    marker_color=[GOLD if g in top_two else ROSE for g in gains],
    text=[f"${g:,}" for g in gains], textposition="outside", textfont_color=CREAM,
    cliponaxis=False,
    customdata=descs,
    hovertemplate="<b>%{y}</b><br>%{customdata}<br>"
                  "Shuffling it raises the average error by $%{x:,.0f}<extra></extra>",
))
# Extra room on the right so the printed values aren't cut off
fig.update_xaxes(title="Increase in average error", tickprefix="$", tickformat=",.0f",
                 range=[0, max(gains) * 1.15])
show(style(fig, height=420))

# ---------------------------------------------------------------- 5. Disclaimer
st.divider()
st.caption("⚠️ Educational project. The model was trained only on house sales in "
           "Ames, Iowa (2006-2010) and may not apply anywhere else. "
           "This is not financial advice.")
