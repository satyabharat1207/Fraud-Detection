import joblib
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import pandas as pd
import numpy as np

def train():
    # Load
    df = pd.read_csv('../data/creditcard.csv')

    # Scale
    amount_scaler = StandardScaler()
    time_scaler = StandardScaler()
    df['Amount'] = amount_scaler.fit_transform(df['Amount'].values.reshape(-1,1)).flatten()
    df['Time'] = time_scaler.fit_transform(df['Time'].values.reshape(-1,1)).flatten()

    # Save scalers
    joblib.dump(amount_scaler, '../model/amount_scaler.pkl')
    joblib.dump(time_scaler, '../model/time_scaler.pkl')
    print("✅ Scalers saved!")

    # Prepare X, y
    X = df.drop('Class', axis=1)
    y = df['Class']

    # Split FIRST then SMOTE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # SMOTE only on training data
    sm = SMOTE(random_state=42, sampling_strategy=0.5)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print(f"After SMOTE: {X_train_res.shape}")
    print(f"Fraud count after SMOTE: {sum(y_train_res==1)}")

    # Train — NO scale_pos_weight since we used SMOTE
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        eval_metric='logloss',
        random_state=42
    )
    model.fit(X_train_res, y_train_res)

    # Evaluate
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(
        y_test,
        model.predict_proba(X_test)[:,1]
    ))

    # Save model
    joblib.dump(model, '../model/fraud_model.pkl')
    print("✅ Model saved!")

if __name__ == "__main__":
    train()