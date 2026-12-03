from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Loan Default Risk Predictor", page_icon="💳", layout="wide")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "loan_default_model.pkl"
COMPARISON_PATH = ROOT / "model_comparison.csv"
METRICS_PATH = ROOT / "test_metrics.csv"

LOCAL_CSV = ROOT / "application_train.csv"
DRIVE_ZIP = Path("/content/drive/MyDrive/application_train.csv.zip")
DATA_PATH = LOCAL_CSV if LOCAL_CSV.exists() else DRIVE_ZIP


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data(nrows=10000):
    return pd.read_csv(DATA_PATH, nrows=nrows)


def add_engineered_features(data):
    data = data.copy()
    if "AGE_YEARS" not in data.columns and "DAYS_BIRTH" in data.columns:
        data["AGE_YEARS"] = -data["DAYS_BIRTH"] / 365.25
    if "EMPLOYED_YEARS" not in data.columns and "DAYS_EMPLOYED" in data.columns:
        days_emp = data["DAYS_EMPLOYED"].replace(365243, np.nan)
        data["EMPLOYED_YEARS"] = -days_emp / 365.25
    if "LOAN_INCOME_RATIO" not in data.columns and {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(data.columns):
        data["LOAN_INCOME_RATIO"] = data["AMT_CREDIT"] / data["AMT_INCOME_TOTAL"].replace(0, np.nan)
    if "ANNUITY_INCOME_RATIO" not in data.columns and {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(data.columns):
        data["ANNUITY_INCOME_RATIO"] = data["AMT_ANNUITY"] / data["AMT_INCOME_TOTAL"].replace(0, np.nan)
    return data


st.title("💳 Loan Default Risk Prediction")
st.caption("Home Credit dataset | Existing trained machine-learning pipeline")

if not MODEL_PATH.exists():
    st.error(f"Model file not found at `{MODEL_PATH}`. Run the `joblib.dump` cell in your notebook first.")
    st.stop()

artifact = load_artifact()
model = artifact["model"]
feature_columns = list(artifact["feature_columns"])
model_name = artifact.get("model_name", "Saved model")

st.success(f"Loaded trained model: {model_name}")
st.write(
    "Enter custom applicant details manually, select a demonstration applicant from the dataset, "
    "or upload a one-row applicant CSV."
)

if not DATA_PATH.exists():
    st.error(f"Dataset not found at `{DATA_PATH}`. Ensure Google Drive is mounted or `application_train.csv` is uploaded.")
    st.stop()

df = add_engineered_features(load_data())

missing_dataset_cols = [c for c in feature_columns if c not in df.columns]
if missing_dataset_cols:
    st.error(f"The dataset is missing {len(missing_dataset_cols)} model features: {missing_dataset_cols[:10]}")
    st.stop()

X = df[feature_columns].copy()
y = df["TARGET"] if "TARGET" in df.columns else None

tab1, tab2, tab3 = st.tabs(["🔮 Predict applicant", "📊 Model performance", "🗂️ Input template"])

# ==========================================
# TAB 1: PREDICT APPLICANT
# ==========================================
with tab1:
    st.subheader("Applicant input")
    source = st.radio(
        "Choose input method",
        ["Manual applicant form", "Select a dataset example", "Upload applicant CSV"],
        horizontal=True,
    )
    applicant = None
    row_index = 0

    if source == "Manual applicant form":
        st.caption("Adjust key financial and personal inputs below. Remaining features default to dataset medians/modes.")

        in1, in2, in3 = st.columns(3)
        income = in1.number_input("Annual Income ($)", min_value=10000.0, max_value=5000000.0, value=150000.0, step=5000.0)
        credit = in2.number_input("Loan Credit Amount ($)", min_value=10000.0, max_value=4000000.0, value=500000.0, step=10000.0)
        annuity = in3.number_input("Annual Loan Annuity ($)", min_value=1000.0, max_value=300000.0, value=25000.0, step=1000.0)

        in4, in5, in6 = st.columns(3)
        age = in4.slider("Applicant Age (Years)", 18, 75, 35)
        emp_years = in5.slider("Years Employed", 0.0, 45.0, 4.0, step=0.5)
        children = in6.number_input("Number of Children", min_value=0, max_value=15, value=0, step=1)

        in7, in8, in9 = st.columns(3)
        contract = in7.selectbox("Contract Type", ["Cash loans", "Revolving loans"])
        own_car = in8.selectbox("Owns a Car?", ["N", "Y"])
        own_realty = in9.selectbox("Owns Realty?", ["Y", "N"])

        # Populate baseline medians/modes for all 121 training features
        input_row = {}
        for col in feature_columns:
            if X[col].dtype == "object":
                input_row[col] = X[col].mode()[0]
            else:
                input_row[col] = float(X[col].median())

        # Override with user inputs and engineered ratios
        input_row["AMT_INCOME_TOTAL"] = float(income)
        input_row["AMT_CREDIT"] = float(credit)
        input_row["AMT_ANNUITY"] = float(annuity)
        input_row["AGE_YEARS"] = float(age)
        input_row["EMPLOYED_YEARS"] = float(emp_years)
        input_row["CNT_CHILDREN"] = int(children)
        input_row["NAME_CONTRACT_TYPE"] = contract
        input_row["FLAG_OWN_CAR"] = own_car
        input_row["FLAG_OWN_REALTY"] = own_realty
        input_row["LOAN_INCOME_RATIO"] = float(credit / income)
        input_row["ANNUITY_INCOME_RATIO"] = float(annuity / income)

        applicant = pd.DataFrame([input_row])[feature_columns]

        r1, r2 = st.columns(2)
        r1.info(f"**Computed Loan-to-Income Ratio:** {input_row['LOAN_INCOME_RATIO']:.2f}x")
        r2.info(f"**Computed Annuity-to-Income Ratio:** {input_row['ANNUITY_INCOME_RATIO']:.2%}")

    elif source == "Select a dataset example":
        max_index = max(0, len(X) - 1)
        row_index = st.number_input("Dataset row number", min_value=0, max_value=max_index, value=0, step=1)
        applicant = X.iloc[[int(row_index)]].copy()
        st.caption("This uses a real feature row from the dataset. TARGET is not passed to the model.")
        with st.expander("View applicant feature values"):
            st.dataframe(applicant.T.rename(columns={applicant.index[0]: "Value"}), use_container_width=True)

    else:
        st.write(
            "Upload a CSV with exactly one applicant row. It must contain every feature column used during training, "
            "with the same column names."
        )
        template = X.iloc[[0]].copy()
        st.download_button(
            "Download one-row CSV template",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="applicant_input_template.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload applicant CSV", type=["csv"], key="applicant_csv")
        if uploaded is not None:
            try:
                incoming = add_engineered_features(pd.read_csv(uploaded))
                missing = [c for c in feature_columns if c not in incoming.columns]
                if len(incoming) != 1:
                    st.error("Please upload exactly one applicant row.")
                elif missing:
                    st.error(f"Missing {len(missing)} required feature columns. Missing examples: {missing[:12]}")
                else:
                    applicant = incoming[feature_columns].copy()
                    st.success("Applicant file loaded. Extra columns are ignored; TARGET is never used for prediction.")
                    with st.expander("Review uploaded applicant features"):
                        st.dataframe(applicant.T.rename(columns={applicant.index[0]: "Value"}), use_container_width=True)
            except Exception as e:
                st.error(f"Could not read the CSV: {e}")

    if applicant is not None:
        if st.button("Predict default risk", type="primary", use_container_width=True):
            try:
                pred = int(model.predict(applicant)[0])
                proba = model.predict_proba(applicant)[0]
                classes = list(model.classes_)
                default_idx = classes.index(1)
                default_probability = float(proba[default_idx])

                if default_probability < 0.10:
                    risk = "Low"
                elif default_probability < 0.25:
                    risk = "Medium"
                else:
                    risk = "High"

                st.divider()
                st.subheader("Prediction result")
                a, b, c = st.columns(3)
                a.metric("Estimated default probability", f"{default_probability:.2%}")
                b.metric("Risk band", risk)
                c.metric("Predicted class", "Default (1)" if pred == 1 else "No default (0)")

                if source == "Select a dataset example" and y is not None:
                    actual_val = int(y.iloc[int(row_index)])
                    st.caption(
                        f"Ground-truth label for row {int(row_index)}: "
                        f"**{'Default (1)' if actual_val == 1 else 'No default (0)'}**"
                    )

                st.progress(min(max(default_probability, 0.0), 1.0))
                st.caption(
                    "Risk bands copied from your notebook: Low < 10%; Medium 10% to < 25%; High ≥ 25%. "
                    "These are demonstration thresholds, not validated lending cut-offs."
                )
            except Exception as e:
                st.error("Prediction failed. Check the model artifact and feature data types.")
                st.exception(e)

# ==========================================
# TAB 2: MODEL PERFORMANCE
# ==========================================
with tab2:
    st.subheader("Model evaluation")
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        st.write("Saved held-out test metrics")
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        if len(metrics):
            row = metrics.iloc[0]
            metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"]
            cols = st.columns(3)
            for i, name in enumerate(metric_names):
                if name in metrics.columns and pd.notna(row[name]):
                    cols[i % 3].metric(name, f"{float(row[name]):.2%}")
    else:
        st.info("Run the `test_metrics.csv` export cell in your notebook to display test results.")

    if COMPARISON_PATH.exists():
        comparison = pd.read_csv(COMPARISON_PATH)
        st.subheader("Validation model comparison")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        if "Model" in comparison.columns and "ROC-AUC" in comparison.columns:
            fig = px.bar(
                comparison,
                x="Model",
                y="ROC-AUC",
                range_y=[0, 1],
                title="Validation ROC-AUC by model",
                text_auto=".3f",
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run the `model_comparison.csv` export cell in your notebook to display comparison.")

# ==========================================
# TAB 3: INPUT TEMPLATE
# ==========================================
with tab3:
    st.subheader("Applicant CSV template")
    st.write(f"The model requires {len(feature_columns)} input features. The target column TARGET must not be included.")
    template = X.iloc[[0]].copy()
    st.download_button(
        "Download full input template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="applicant_input_template.csv",
        mime="text/csv",
    )
    st.dataframe(template, use_container_width=True)

st.divider()
st.warning(
    "Educational demonstration only. Do not use this model to approve or reject real loan applications. "
    "The training data may contain historical bias. Predictions require human review, and probabilities "
    "and risk bands should be independently validated and calibrated before any consequential use."
)
