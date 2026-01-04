import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# Streamlit Config
# --------------------------------------------------
st.set_page_config(
    page_title="ModelArena",
    layout="wide"
)

# --------------------------------------------------
# Session State Init
# --------------------------------------------------
if "results_df" not in st.session_state:
    st.session_state.results_df = None

# --------------------------------------------------
# Load Data
# --------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/loan_data.csv")

df = load_data()

# --------------------------------------------------
# Feature / Target Split
# --------------------------------------------------
TARGET = "loan_status"

X = df.drop(columns=[TARGET])
y = df[TARGET]

num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

# --------------------------------------------------
# Preprocessing Pipeline
# --------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ]
)

# --------------------------------------------------
# Sidebar Controls
# --------------------------------------------------
st.sidebar.title("Model Controls")

test_size = st.sidebar.slider(
    "Test Size",
    min_value=0.2,
    max_value=0.4,
    value=0.3,
    step=0.05
)

dt_max_depth = st.sidebar.slider(
    "Decision Tree Max Depth",
    2, 20, 5
)

rf_estimators = st.sidebar.slider(
    "Random Forest Trees",
    50, 300, 100, step=50
)

# --------------------------------------------------
# Train / Test Split (FAIR & FIXED)
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# Models
# --------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=dt_max_depth,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=rf_estimators,
        random_state=42
    )
}

# --------------------------------------------------
# Navigation
# --------------------------------------------------
page = st.sidebar.radio(
    "Navigate",
    ["Model Training & Comparison", "Best Model Selection & Insights"]
)

# ==================================================
# PAGE 1: MODEL TRAINING & COMPARISON
# ==================================================
if page == "Model Training & Comparison":

    st.title("Model Training & Comparison")

    results = []

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model)
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred)
        })

    results_df = pd.DataFrame(results)
    st.session_state.results_df = results_df

    st.subheader("Performance Comparison")
    st.dataframe(
        results_df.style.highlight_max(
            axis=0,
            color="lightgreen"
        )
    )

# ==================================================
# PAGE 2: BEST MODEL & INSIGHTS
# ==================================================
else:

    st.title("Best Model Selection & Insights")

    results_df = st.session_state.results_df

    if results_df is None:
        st.warning("Please train models first on Page 1.")
        st.stop()

    # Best Model (F1 Score based)
    best_model = results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]

    st.success(f"Best Model: {best_model['Model']}")

    # --------------------------------------------------
    # Performance Visualization
    # --------------------------------------------------
    st.subheader("Metric Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))

    melted = results_df.melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score"
    )

    sns.barplot(
        data=melted,
        x="Model",
        y="Score",
        hue="Metric",
        ax=ax
    )

    plt.xticks(rotation=15)
    st.pyplot(fig)

    # --------------------------------------------------
    # Auto Insights
    # --------------------------------------------------
    st.subheader("Auto-Generated Insights")

    st.markdown("""
    **Model Behavior Analysis:**

    - **Logistic Regression** shows stable performance but may underfit due to linear assumptions.
    - **Decision Tree** is sensitive to depth and can overfit when overly complex.
    - **Random Forest** generally provides the best generalization by averaging multiple trees.

    **Model Selection Rationale:**
    - The best model is chosen using **F1 Score**, ensuring a balance between precision and recall.
    - This is critical for loan default prediction where false positives and false negatives both matter.
    """)

