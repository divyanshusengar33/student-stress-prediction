"""
Student Stress Level Prediction — Interactive Streamlit App
=============================================================
Upload your student_stress_prediction dataset, explore it, train and
compare multiple ML models, then get live stress-level predictions
through a friendly form (sliders / dropdowns) instead of editing code.
"""

import io
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Optional boosters — app still works fine without them installed
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Stress Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

TARGET_COL = "stress_level"
ID_COL = "student_id"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def make_demo_data(n=2000, seed=42) -> pd.DataFrame:
    """Synthetic dataset with the same schema, for trying the app with no upload."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "student_id": np.arange(1, n + 1),
        "age": rng.integers(17, 26, n).astype(float),
        "gender": rng.choice(["Male", "Female", "Other"], n),
        "academic_year": rng.choice(["1st Year", "2nd Year", "3rd Year", "4th Year"], n),
        "study_hours_per_day": rng.normal(3.3, 1.6, n).clip(0, 16),
        "sleep_hours_per_day": rng.normal(7.1, 1.5, n).clip(0, 14),
        "screen_time_hours": rng.normal(4.6, 2.0, n).clip(0, 18),
        "social_media_hours": rng.normal(2.2, 1.4, n).clip(0, 12),
        "physical_activity_hours": rng.normal(1.3, 0.9, n).clip(0, 8),
        "attendance_percentage": rng.normal(87, 10, n).clip(10, 100),
        "gpa_cgpa": rng.normal(7.2, 1.1, n).clip(0, 10),
        "extracurricular_hours": rng.normal(2.0, 1.4, n).clip(0, 12),
        "part_time_job": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "family_support_score": rng.integers(1, 6, n).astype(float),
        "financial_stress_score": rng.integers(1, 6, n).astype(float),
        "relationship_status": rng.choice(["Single", "In a relationship"], n),
        "bmi": rng.normal(21.4, 3.2, n).clip(12, 45),
        "commute_time_minutes": rng.normal(35, 15, n).clip(0, 150),
        "num_siblings": rng.integers(0, 6, n).astype(float),
        "caffeine_cups_per_day": rng.normal(1.9, 1.3, n).clip(0, 12),
    })
    score = (
        (10 - df["sleep_hours_per_day"]) * 0.4
        + df["screen_time_hours"] * 0.3
        + df["financial_stress_score"] * 0.6
        - df["family_support_score"] * 0.4
        + rng.normal(0, 2, n)
    )
    df[TARGET_COL] = pd.cut(score, bins=3, labels=["Low", "Medium", "High"])
    df[TARGET_COL] = df[TARGET_COL].astype(str)
    return df


import re


def sanitize_columns(df: pd.DataFrame):
    """LightGBM (and some other libs) reject special/JSON characters in feature
    names. Replace anything that isn't alphanumeric/underscore with '_' and
    de-duplicate any resulting collisions. Returns the renamed df plus a
    dict mapping new_name -> original_name (for reference/display)."""
    rename_map = {}
    seen = {}
    for col in df.columns:
        safe = re.sub(r"[^0-9a-zA-Z_]+", "_", str(col)).strip("_")
        if not safe:
            safe = "col"
        if safe[0].isdigit():
            safe = f"c_{safe}"
        if safe in seen:
            seen[safe] += 1
            safe = f"{safe}_{seen[safe]}"
        else:
            seen[safe] = 0
        rename_map[col] = safe
    df = df.rename(columns=rename_map)
    original_names = {v: k for k, v in rename_map.items()}
    return df, original_names


def clean_data(df: pd.DataFrame):
    """Replicates the notebook's cleaning: median-fill numeric, mode-fill categorical."""
    df = df.copy()
    numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns
    categorical_columns = df.select_dtypes(include="object").columns
    categorical_columns = [c for c in categorical_columns if c != TARGET_COL]

    df[numerical_columns] = df[numerical_columns].fillna(df[numerical_columns].median())
    for col in categorical_columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    if df[TARGET_COL].dtype == object:
        df[TARGET_COL] = df[TARGET_COL].fillna(df[TARGET_COL].mode()[0])

    return df, list(numerical_columns), list(categorical_columns)


@st.cache_resource(show_spinner=False)
def train_all_models(df: pd.DataFrame, test_size: float, seed: int):
    df_clean, numerical_columns, categorical_columns = clean_data(df)

    # Sanitize column names so libraries like LightGBM (which reject special/
    # JSON characters such as {, }, ", :, [, ] in feature names) don't choke.
    # sanitize_columns renames df_clean's columns; original_col_names maps
    # new_name -> old_name so we can translate the lists clean_data gave us.
    df_clean, original_col_names = sanitize_columns(df_clean)
    rename_lookup = {old: new for new, old in original_col_names.items()}
    numerical_columns = [rename_lookup.get(c, c) for c in numerical_columns]
    categorical_columns = [rename_lookup.get(c, c) for c in categorical_columns]
    target_col = rename_lookup.get(TARGET_COL, TARGET_COL)

    # Encode categoricals (including target) and remember mappings for the UI
    encoders = {}
    for col in categorical_columns:
        le = LabelEncoder()
        df_clean[col] = le.fit_transform(df_clean[col])
        encoders[col] = le

    target_encoder = LabelEncoder()
    df_clean[target_col] = target_encoder.fit_transform(df_clean[target_col].astype(str))

    feature_cols = [c for c in df_clean.columns if c != target_col]
    X = df_clean[feature_cols]
    y = df_clean[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    model_defs = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(random_state=seed),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=seed),
        "Naive Bayes": GaussianNB(),
    }
    if HAS_XGB:
        model_defs["XGBoost"] = XGBClassifier(random_state=seed, eval_metric="mlogloss")
    if HAS_LGBM:
        model_defs["LightGBM"] = LGBMClassifier(random_state=seed, verbose=-1)

    results = {}
    trained_models = {}
    for name, model in model_defs.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        trained_models[name] = model

    accuracy_table = (
        pd.DataFrame({"Model": list(results.keys()), "Accuracy": list(results.values())})
        .sort_values("Accuracy", ascending=False)
        .reset_index(drop=True)
    )

    best_name = accuracy_table.iloc[0]["Model"]
    best_model = trained_models[best_name]
    best_preds = best_model.predict(X_test)

    return {
        "trained_models": trained_models,
        "accuracy_table": accuracy_table,
        "best_name": best_name,
        "best_model": best_model,
        "encoders": encoders,
        "target_encoder": target_encoder,
        "feature_cols": feature_cols,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "best_preds": best_preds,
        "df_clean": df_clean,
        "original_col_names": original_col_names,  # sanitized_name -> original_name
        "target_col": target_col,
        "id_col": rename_lookup.get(ID_COL, ID_COL),
    }


def model_pickle_bytes(model) -> bytes:
    buf = io.BytesIO()
    pickle.dump(model, buf)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Sidebar — data source & settings
# --------------------------------------------------------------------------
st.sidebar.title("🧠 Stress Predictor")
st.sidebar.caption("Upload your dataset or try the built-in demo data.")

uploaded_file = st.sidebar.file_uploader("Upload student_stress_prediction.csv", type=["csv"])
use_demo = st.sidebar.checkbox("Use demo data instead", value=uploaded_file is None)

st.sidebar.divider()
test_size = st.sidebar.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
seed = st.sidebar.number_input("Random seed", value=42, step=1)
st.sidebar.divider()
st.sidebar.info(
    "Tip: after training, head to **🔮 Predict** to try your own inputs "
    "and get an instant stress-level prediction."
)

if uploaded_file is not None and not use_demo:
    raw_df = load_data(uploaded_file.getvalue())
    data_source = uploaded_file.name
elif use_demo:
    raw_df = make_demo_data()
    data_source = "demo (synthetic) data"
else:
    raw_df = None
    data_source = None

if raw_df is not None and TARGET_COL not in raw_df.columns:
    st.error(f"This file has no '{TARGET_COL}' column — please upload the correct dataset.")
    raw_df = None


# --------------------------------------------------------------------------
# Main tabs
# --------------------------------------------------------------------------
st.title("🧠 Student Stress Level Prediction")
st.caption("An interactive workspace for exploring, training, and predicting student stress levels.")

tab_overview, tab_train, tab_predict, tab_importance = st.tabs(
    ["📊 Data Overview", "🤖 Train & Compare", "🔮 Predict", "⭐ Feature Importance"]
)

# ---- Tab 1: Data Overview -------------------------------------------------
with tab_overview:
    if raw_df is None:
        st.warning("Upload a CSV in the sidebar (or check 'Use demo data') to get started.")
    else:
        st.success(f"Loaded **{data_source}** — {raw_df.shape[0]:,} rows × {raw_df.shape[1]} columns")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{raw_df.shape[0]:,}")
        c2.metric("Columns", raw_df.shape[1])
        c3.metric("Missing cells", f"{int(raw_df.isnull().sum().sum()):,}")
        c4.metric("Duplicate rows", int(raw_df.duplicated().sum()))

        st.subheader("Preview")
        st.dataframe(raw_df.head(20), use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Missing values per column")
            missing = raw_df.isnull().sum()
            missing = missing[missing > 0].sort_values(ascending=False)
            if len(missing):
                st.bar_chart(missing)
            else:
                st.info("No missing values 🎉")

        with col_b:
            st.subheader(f"Distribution of {TARGET_COL}")
            st.bar_chart(raw_df[TARGET_COL].value_counts())

        st.subheader("Summary statistics")
        st.dataframe(raw_df.describe(), use_container_width=True)

        with st.expander("Column data types"):
            st.dataframe(raw_df.dtypes.astype(str).rename("dtype"), use_container_width=True)

# ---- Tab 2: Train & Compare ------------------------------------------------
with tab_train:
    if raw_df is None:
        st.warning("Load data first from the sidebar.")
    else:
        st.write(
            "This mirrors the notebook pipeline: median/mode-fill missing values, "
            "label-encode categoricals, split, then train and compare several classifiers."
        )
        run = st.button("🚀 Train all models", type="primary")

        cache_key = f"trained::{data_source}::{test_size}::{seed}::{raw_df.shape}"
        if run or st.session_state.get("last_key") == cache_key:
            with st.spinner("Training models... this can take a moment"):
                results = train_all_models(raw_df, test_size, seed)
            st.session_state["results"] = results
            st.session_state["last_key"] = cache_key

        results = st.session_state.get("results")
        if results is None:
            st.info("Click **Train all models** to begin.")
        else:
            st.subheader("Model accuracy comparison")
            acc_table = results["accuracy_table"]
            col1, col2 = st.columns([1, 1])
            with col1:
                st.dataframe(
                    acc_table.style.format({"Accuracy": "{:.4f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            with col2:
                st.bar_chart(acc_table.set_index("Model")["Accuracy"])

            st.success(
                f"🏆 Best model: **{results['best_name']}** "
                f"(accuracy = {acc_table.iloc[0]['Accuracy']:.4f})"
            )

            st.subheader("Classification report (best model)")

            class_labels = list(range(len(results["target_encoder"].classes_)))
            class_names = list(results["target_encoder"].classes_)

            report = classification_report(
                results["y_test"],
                results["best_preds"],
                labels=class_labels,
                target_names=class_names,
                output_dict=True,
                zero_division=0,
            )
            st.dataframe(pd.DataFrame(report).T, use_container_width=True)

            st.subheader("Confusion matrix (best model)")
            fig, ax = plt.subplots(figsize=(4.5, 4))
            ConfusionMatrixDisplay.from_predictions(
                results["y_test"],
                results["best_preds"],
                labels=class_labels,
                display_labels=class_names,
                ax=ax,
                colorbar=False,
            )
            st.pyplot(fig, use_container_width=False)

            st.download_button(
                "💾 Download best model (.pkl)",
                data=model_pickle_bytes(results["best_model"]),
                file_name="student_stress_model.pkl",
                mime="application/octet-stream",
            )

# ---- Tab 3: Predict --------------------------------------------------------
with tab_predict:
    results = st.session_state.get("results")
    if raw_df is None:
        st.warning("Load data first from the sidebar.")
    elif results is None:
        st.info("Train the models in **🤖 Train & Compare** first.")
    else:
        st.write("Fill in a student's profile below to predict their stress level.")

        df_clean = results["df_clean"]
        feature_cols = results["feature_cols"]
        numerical_columns = results["numerical_columns"]
        categorical_columns = results["categorical_columns"]
        encoders = results["encoders"]
        id_col = results["id_col"]
        original_col_names = results["original_col_names"]  # sanitized -> original

        model_choice = st.selectbox(
            "Model to use for prediction",
            options=list(results["trained_models"].keys()),
            index=list(results["trained_models"].keys()).index(results["best_name"]),
        )

        with st.form("prediction_form"):
            user_input = {}
            cols = st.columns(3)
            i = 0
            for col in feature_cols:
                target_col_widget = cols[i % 3]
                i += 1
                if col == id_col:
                    # Not a meaningful predictor for a *new* student; default to median
                    user_input[col] = float(df_clean[col].median())
                    continue
                raw_col = original_col_names.get(col, col)  # raw_df still has original names
                if col in categorical_columns:
                    options = list(encoders[col].classes_)
                    choice = target_col_widget.selectbox(col.replace("_", " ").title(), options)
                    user_input[col] = encoders[col].transform([choice])[0]
                else:
                    lo = float(raw_df[raw_col].min())
                    hi = float(raw_df[raw_col].max())
                    default = float(raw_df[raw_col].median())
                    step = 1.0 if raw_col in ("age", "num_siblings") else round((hi - lo) / 100, 2) or 0.1
                    user_input[col] = target_col_widget.slider(
                        col.replace("_", " ").title(), min_value=lo, max_value=hi,
                        value=default, step=step,
                    )
            submitted = st.form_submit_button("🔮 Predict stress level", type="primary")

        if submitted:
            model = results["trained_models"][model_choice]
            input_df = pd.DataFrame([user_input])[feature_cols]
            pred_encoded = model.predict(input_df)[0]
            pred_label = results["target_encoder"].inverse_transform([pred_encoded])[0]

            st.subheader("Result")
            color = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(str(pred_label), "🔮")
            st.markdown(f"### {color} Predicted stress level: **{pred_label}**")

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_df)[0]
                classes = results["target_encoder"].inverse_transform(
                    np.arange(len(proba))
                )
                proba_df = pd.DataFrame({"Stress Level": classes, "Probability": proba}).sort_values(
                    "Probability", ascending=False
                )
                st.bar_chart(proba_df.set_index("Stress Level")["Probability"])

# ---- Tab 4: Feature Importance --------------------------------------------
with tab_importance:
    results = st.session_state.get("results")
    if raw_df is None:
        st.warning("Load data first from the sidebar.")
    elif results is None:
        st.info("Train the models in **🤖 Train & Compare** first.")
    else:
        model = results["best_model"]
        if hasattr(model, "feature_importances_"):
            importance = pd.DataFrame({
                "Feature": results["feature_cols"],
                "Importance": model.feature_importances_,
            }).sort_values("Importance", ascending=False)

            st.subheader(f"Feature importance — {results['best_name']}")
            st.bar_chart(importance.set_index("Feature")["Importance"])
            st.dataframe(importance, use_container_width=True, hide_index=True)

            st.download_button(
                "💾 Download feature importance (.csv)",
                data=importance.to_csv(index=False).encode(),
                file_name="feature_importance.csv",
                mime="text/csv",
            )
        else:
            st.info(f"Feature importance isn't available for **{results['best_name']}** "
                     "(only tree-based models like Decision Tree / Random Forest / XGBoost / LightGBM expose it).")
