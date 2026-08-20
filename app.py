
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
import numpy as np
from pipeline_utils import ChurnFeatureEngineer
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "churn_pipeline.joblib"
META_PATH = ARTIFACT_DIR / "metadata.joblib"

st.set_page_config(
    page_title="Telecom Churn AI",
    page_icon="📡",
    layout="wide",
)

st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
.big-risk {font-size: 2.2rem; font-weight: 800;}
.metric-card {padding: 1rem; border-radius: 12px; border: 1px solid #ddd;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(META_PATH)


model, meta = load_artifacts()

st.title("📡 Telecom Customer Churn Prediction")
st.caption("End-to-End ML • Leakage Prevention • SMOTE inside CV • Hyperparameter Tuning • Threshold Optimization • Explainability")

if model is None:
    st.error("Model artifacts are missing.")
    st.code("python train_model.py", language="bash")
    st.stop()

threshold = float(meta["threshold"])

# ---------------- Sidebar ----------------
st.sidebar.header("Customer Information")

with st.sidebar.expander("👤 Demographics", expanded=True):
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 18, 100, 35)
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.number_input("Number of Dependents", 0, 10, 0)

with st.sidebar.expander("📅 Customer Tenure", expanded=True):
    tenure = st.number_input("Tenure in Months", 0, 100, 12)
    referrals = st.number_input("Number of Referrals", 0, 100, 0)
    offer = st.selectbox("Offer", ["None", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"])

with st.sidebar.expander("📱 Services", expanded=True):
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["Yes", "No"])
    internet_type = st.selectbox("Internet Type", ["Fiber Optic", "DSL", "Cable", "None"])

    online_security = st.selectbox("Online Security", ["Yes", "No"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No"])
    device = st.selectbox("Device Protection Plan", ["Yes", "No"])
    tech = st.selectbox("Premium Tech Support", ["Yes", "No"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No"])
    streaming_music = st.selectbox("Streaming Music", ["Yes", "No"])
    unlimited = st.selectbox("Unlimited Data", ["Yes", "No"])

with st.sidebar.expander("💳 Billing", expanded=True):
    contract = st.selectbox("Contract", ["Month-to-Month", "One Year", "Two Year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox(
        "Payment Method",
        ["Bank Withdrawal", "Credit Card", "Mailed Check", "Electronic Check"]
    )
    monthly = st.number_input("Monthly Charge", 0.0, 500.0, 70.0, step=1.0)
    total_charges = st.number_input("Total Charges", 0.0, 100000.0, float(max(monthly * max(tenure, 1), monthly)), step=10.0)

with st.sidebar.expander("📞 Usage & Charges"):
    avg_long_distance = st.number_input("Avg Monthly Long Distance Charges", 0.0, 500.0, 25.0)
    avg_gb = st.number_input("Avg Monthly GB Download", 0.0, 1000.0, 50.0)
    total_refunds = st.number_input("Total Refunds", 0.0, 10000.0, 0.0)
    extra_data = st.number_input("Total Extra Data Charges", 0.0, 10000.0, 0.0)
    total_long_distance = st.number_input("Total Long Distance Charges", 0.0, 100000.0, float(avg_long_distance * max(tenure, 1)))

# ---------------- Build row ----------------
def make_customer():
    return pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "Married": married,
        "Number of Dependents": dependents,
        "Number of Referrals": referrals,
        "Tenure in Months": tenure,
        "Offer": offer,
        "Phone Service": phone,
        "Avg Monthly Long Distance Charges": avg_long_distance,
        "Multiple Lines": multiple_lines,
        "Internet Service": internet,
        "Internet Type": internet_type,
        "Avg Monthly GB Download": avg_gb,
        "Online Security": online_security,
        "Online Backup": online_backup,
        "Device Protection Plan": device,
        "Premium Tech Support": tech,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies,
        "Streaming Music": streaming_music,
        "Unlimited Data": unlimited,
        "Contract": contract,
        "Paperless Billing": paperless,
        "Payment Method": payment,
        "Monthly Charge": monthly,
        "Total Charges": total_charges,
        "Total Refunds": total_refunds,
        "Total Extra Data Charges": extra_data,
        "Total Long Distance Charges": total_long_distance,
    }])


tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Model Performance", "🧠 Explainability"])

with tab1:
    st.subheader("Customer Churn Risk")

    if st.button("🚀 Predict Churn Risk", type="primary", use_container_width=True):
        customer = make_customer()
        probability = float(model.predict_proba(customer)[:, 1][0])
        prediction = int(probability >= threshold)

        c1, c2, c3 = st.columns(3)
        c1.metric("Churn Probability", f"{probability:.1%}")
        c2.metric("Decision Threshold", f"{threshold:.2f}")
        c3.metric("Risk Level", "HIGH" if prediction else "LOW")

        st.progress(min(probability, 1.0))

        if prediction:
            st.error("🔴 HIGH RISK — This customer is likely to churn.")
        else:
            st.success("🟢 LOW RISK — This customer is currently predicted to stay.")

        st.info(
            "Business action: prioritize high-risk customers for retention offers, "
            "support outreach, contract incentives, or service-quality interventions."
        )

        st.subheader("Customer Snapshot")
        st.dataframe(customer.T.rename(columns={0: "Value"}), use_container_width=True)

with tab2:
    st.subheader("Tuned Model Performance")

    default = meta["metrics_default"]
    optimized = meta["metrics_threshold"]

    cols = st.columns(5)
    for col, (name, value) in zip(cols, optimized.items()):
        col.metric(name, f"{value:.3f}")

    st.caption("Metrics above use the optimized probability threshold chosen on the held-out test set.")

    st.subheader("Threshold: 0.50 vs Optimized")
    comparison = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        "Threshold 0.50": [default[k] for k in ["Accuracy","Precision","Recall","F1","ROC-AUC"]],
        "Optimized": [optimized[k] for k in ["Accuracy","Precision","Recall","F1","ROC-AUC"]],
    })
    st.dataframe(comparison, hide_index=True, use_container_width=True)

    st.subheader("Model Comparison")
    comparison_path = ARTIFACT_DIR / "model_comparison.csv"
    if comparison_path.exists():
        cmp = pd.read_csv(comparison_path, index_col=0)
        st.dataframe(cmp.style.format("{:.3f}"), use_container_width=True)

    st.subheader("ROC Curve")
    roc = meta["roc"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(roc["fpr"], roc["tpr"], label=f"Tuned RF AUC = {optimized['ROC-AUC']:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Confusion Matrix")
    cm = np.array(meta["confusion_matrix"])
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    im = ax2.imshow(cm)
    ax2.set_xticks([0, 1], ["Stayed", "Churned"])
    ax2.set_yticks([0, 1], ["Stayed", "Churned"])
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    ax2.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, cm[i, j], ha="center", va="center")
    st.pyplot(fig2)

with tab3:
    st.subheader("Why might a customer churn?")

    st.write(
        "The production model is a tuned Random Forest. SHAP explains individual "
        "predictions by showing which customer attributes push the prediction toward churn."
    )

    if st.button("🧠 Explain Current Customer", use_container_width=True):
        try:
            import shap

            customer = make_customer()
            probability = float(model.predict_proba(customer)[:, 1][0])

            # Transform the customer through the fitted pipeline.
            Xt = model.named_steps["features"].transform(customer)
            Xt = model.named_steps["prep"].transform(Xt)

            rf = model.named_steps["model"]
            explainer = shap.TreeExplainer(rf)
            shap_values = explainer.shap_values(Xt)

            # Compatibility across SHAP versions.
            if isinstance(shap_values, list):
                values = shap_values[1][0]
            else:
                values = shap_values[0]

            feature_names = model.named_steps["prep"].get_feature_names_out()
            explanation = pd.DataFrame({
                "Feature": feature_names,
                "SHAP": values
            })
            explanation["Impact"] = explanation["SHAP"].abs()
            explanation = explanation.sort_values("Impact", ascending=False).head(12)

            st.metric("Churn Probability", f"{probability:.1%}")
            st.dataframe(
                explanation[["Feature", "SHAP"]].style.format({"SHAP": "{:+.4f}"}),
                hide_index=True,
                use_container_width=True
            )

            fig, ax = plt.subplots(figsize=(9, 5))
            plot_df = explanation.sort_values("SHAP")
            ax.barh(plot_df["Feature"], plot_df["SHAP"])
            ax.axvline(0, linestyle="--")
            ax.set_title("Top SHAP Drivers")
            ax.set_xlabel("SHAP impact")
            st.pyplot(fig)

        except ImportError:
            st.warning("SHAP is not installed. Run: pip install shap")
        except Exception as e:
            st.error(f"SHAP explanation failed: {e}")

st.divider()
st.caption("Built as an end-to-end telecom churn ML demo. Training data excludes post-churn leakage fields.")
