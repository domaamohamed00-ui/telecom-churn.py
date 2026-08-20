import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BINARY_MAP = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
DROP_COLS = ["city", "Zip Code", "Total Revenue"]
LEAKAGE_COLS = ["Customer Status", "Churn Category", "Churn Reason"]
SERVICE_YN_COLS = [
    "Online Security", "Online Backup", "Device Protection", 
    "Tech Support", "Streaming TV", "Streaming Movies"
]

class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        
        # 1. إزالة أعمدة الـ Leakage
        drop_cols = [c for c in LEAKAGE_COLS + DROP_COLS if c in X.columns]
        if drop_cols:
            X = X.drop(columns=drop_cols, errors="ignore")
            
        # 2. ضمان وجود أعمدة الخدمات
        for c in SERVICE_YN_COLS:
            if c not in X.columns:
                X[c] = "No"

        # 3. حساب الميزات المشتقة (Feature Engineering)
        if 'Num_Services' not in X.columns:
            X['Num_Services'] = (X[SERVICE_YN_COLS] == 'Yes').sum(axis=1)

        if 'Tenure in Months' in X.columns and 'Tenure_Group' not in X.columns:
            X['Tenure_Group'] = pd.cut(
                X['Tenure in Months'], 
                bins=[-1, 12, 24, 48, 72, np.inf], 
                labels=['0-1 Yr', '1-2 Yrs', '2-4 Yrs', '4-6 Yrs', '>6 Yrs']
            ).astype(str)

        if 'Number of Referrals' in X.columns and 'Referral_Flag' not in X.columns:
            X['Referral_Flag'] = (X['Number of Referrals'] > 0).astype(int)

        if 'Tenure in Months' in X.columns and 'Is_New_Customer' not in X.columns:
            X['Is_New_Customer'] = (X['Tenure in Months'] <= 6).astype(int)

        if 'Total Charges' in X.columns and 'Tenure in Months' in X.columns and 'Avg_Monthly_Spend' not in X.columns:
            X['Avg_Monthly_Spend'] = X['Total Charges'] / (X['Tenure in Months'].replace(0, 1))

        # 4. تعبئة أي أعمدة ناقصة بقيم افتراضية
        default_cols = {
            'Latitude': 0.0,
            'Longitude': 0.0,
            'Offer': 'None'
        }
        for col, default_val in default_cols.items():
            if col not in X.columns:
                X[col] = default_val

        return X