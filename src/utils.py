import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
import joblib

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    # Use numpy arrays — no column names!
    amount_scaler = StandardScaler()
    time_scaler = StandardScaler()

    amount_values = df['Amount'].values.reshape(-1, 1)
    time_values = df['Time'].values.reshape(-1, 1)

    df['Amount'] = amount_scaler.fit_transform(amount_values).flatten()
    df['Time'] = time_scaler.fit_transform(time_values).flatten()

    joblib.dump(amount_scaler, '../model/amount_scaler.pkl')
    joblib.dump(time_scaler, '../model/time_scaler.pkl')
    print("✅ Scalers saved!")

    X = df.drop('Class', axis=1)
    y = df['Class']
    return X, y

def split_and_resample(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    return X_train_res, X_test, y_train_res, y_test