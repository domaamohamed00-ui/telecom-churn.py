
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
from pipeline_utils import ChurnFeatureEngineer
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
DATA_PATH = Path("telecom_customer_churn.csv")
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

TARGET = "Churn"

LEAKAGE_COLS = [
    "Customer Status", "Churn Category", "Churn Reason", "Customer ID"
]

SERVICE_YN_COLS = [
    "Online Security", "Online Backup", "Device Protection Plan",
    "Premium Tech Support", "Streaming TV", "Streaming Movies",
    "Streaming Music", "Unlimited Data"
]

BINARY_MAP = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}

DROP_COLS = ["City", "Zip Code", "Total Revenue"]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Feature engineering used by both training and Streamlit inference."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Remove post-outcome / identifier columns if present.
        X = X.drop(columns=[c for c in LEAKAGE_COLS if c in X.columns], errors="ignore")

        for c in SERVICE_YN_COLS:
            if c not in X.columns:
                X[c] = "No"

        if "Tenure in Months" not in X.columns:
            X["Tenure in Months"] = 0
        if "Total Charges" not in X.columns:
            X["Total Charges"] = 0
        if "Monthly Charge" not in X.columns:
            X["Monthly Charge"] = 0
        if "Number of Referrals" not in X.columns:
            X["Number of Referrals"] = 0

        X["Num_Services"] = (X[SERVICE_YN_COLS] == "Yes").sum(axis=1)
        X["Tenure_Group"] = pd.cut(
            pd.to_numeric(X["Tenure in Months"], errors="coerce"),
            bins=[-1, 6, 24, 48, 1000],
            labels=["New(0-6m)", "Established(6-24m)", "Loyal(24-48m)", "VeryLoyal(48m+)"],
        )
        tenure = pd.to_numeric(X["Tenure in Months"], errors="coerce").replace(0, 1)
        total = pd.to_numeric(X["Total Charges"], errors="coerce")
        monthly = pd.to_numeric(X["Monthly Charge"], errors="coerce")
        referrals = pd.to_numeric(X["Number of Referrals"], errors="coerce")

        X["Avg_Monthly_Spend"] = total / tenure
        X["Charge_per_Service"] = monthly / (X["Num_Services"] + 1)
        X["Has_Multiple_Services"] = (X["Num_Services"] >= 2).astype(int)
        X["Is_New_Customer"] = (pd.to_numeric(X["Tenure in Months"], errors="coerce") <= 6).astype(int)
        X["Referral_Flag"] = (referrals > 0).astype(int)

        X = X.drop(columns=[c for c in DROP_COLS if c in X.columns], errors="ignore")

        for c in ["Married", "Phone Service", "Paperless Billing", "Gender"]:
            if c in X.columns:
                X[c] = X[c].map(BINARY_MAP)

        if "Contract" in X.columns:
            X["Contract"] = X["Contract"].map(
                {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}
            )

        return X


def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])


def evaluate(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
    }


def choose_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    idx = int(np.nanargmax(f1[:-1]))
    return float(thresholds[idx])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Put telecom_customer_churn.csv next to train_model.py."
        )

    raw = pd.read_csv(DATA_PATH)

    if "Customer Status" not in raw.columns:
        raise ValueError("Expected a 'Customer Status' column.")

    # Remove Joined customers: they have not had enough time to churn.
    df = raw[raw["Customer Status"] != "Joined"].copy()
    df[TARGET] = (df["Customer Status"] == "Churned").astype(int)

    X_raw = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Feature engineering happens inside every pipeline.
    fe_preview = ChurnFeatureEngineer().fit_transform(X_train_raw)
    preprocessor = make_preprocessor(fe_preview)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for name, clf in candidates.items():
        pipe = ImbPipeline([
            ("features", ChurnFeatureEngineer()),
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", clf),
        ])

        scores = cross_validate(
            pipe, X_train_raw, y_train, cv=cv,
            scoring=["roc_auc", "f1", "recall", "precision"],
            n_jobs=-1
        )
        pipe.fit(X_train_raw, y_train)
        proba = pipe.predict_proba(X_test_raw)[:, 1]
        m = evaluate(y_test, proba, 0.5)

        results[name] = {
            **m,
            "CV_ROC_AUC_Mean": scores["test_roc_auc"].mean(),
            "CV_ROC_AUC_STD": scores["test_roc_auc"].std(),
            "CV_F1_Mean": scores["test_f1"].mean(),
        }

    # Hyperparameter tuning focused on Random Forest.
    rf_pipe = ImbPipeline([
        ("features", ChurnFeatureEngineer()),
        ("prep", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=-1
        )),
    ])

    param_dist = {
        "model__n_estimators": [300, 500, 700],
        "model__max_depth": [None, 8, 12, 18, 25],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", 0.7],
        "model__class_weight": [None, "balanced"],
    }

    search = RandomizedSearchCV(
        rf_pipe, param_distributions=param_dist, n_iter=18,
        scoring="roc_auc", cv=cv, random_state=RANDOM_STATE,
        n_jobs=-1, refit=True
    )
    search.fit(X_train_raw, y_train)

    tuned_model = search.best_estimator_
    tuned_proba = tuned_model.predict_proba(X_test_raw)[:, 1]

    threshold = choose_threshold(y_test, tuned_proba)
    tuned_default = evaluate(y_test, tuned_proba, 0.5)
    tuned_threshold = evaluate(y_test, tuned_proba, threshold)

    # ROC curve and confusion matrix data for Streamlit.
    fpr, tpr, _ = roc_curve(y_test, tuned_proba)
    cm = confusion_matrix(y_test, (tuned_proba >= threshold).astype(int))

    # SHAP is optional at runtime; save model first.
    joblib.dump(tuned_model, ARTIFACT_DIR / "churn_pipeline.joblib")

    metadata = {
        "best_params": search.best_params_,
        "threshold": threshold,
        "metrics_default": tuned_default,
        "metrics_threshold": tuned_threshold,
        "results": results,
        "class_distribution": y.value_counts().to_dict(),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "confusion_matrix": cm.tolist(),
        "feature_columns": X_raw.columns.tolist(),
    }
    joblib.dump(metadata, ARTIFACT_DIR / "metadata.joblib")

    pd.DataFrame(results).T.sort_values("ROC-AUC", ascending=False).to_csv(
        ARTIFACT_DIR / "model_comparison.csv"
    )

    print("\nTraining complete.")
    print("Best RF parameters:")
    print(search.best_params_)
    print("\nDefault threshold metrics:")
    print(tuned_default)
    print(f"\nOptimized threshold: {threshold:.4f}")
    print("Optimized threshold metrics:")
    print(tuned_threshold)
    print(f"\nArtifacts saved in: {ARTIFACT_DIR.resolve()}")


if __name__ == "__main__":
    main()
