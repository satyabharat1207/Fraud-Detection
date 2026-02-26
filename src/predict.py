import joblib
import numpy as np

def predict(features: list):
    model = joblib.load('../model/fraud_model.pkl')
    amount_scaler = joblib.load('../model/amount_scaler.pkl')
    time_scaler = joblib.load('../model/time_scaler.pkl')

    data = np.array(features, dtype=float).reshape(1, -1)

    # CORRECT ORDER from dataset:
    # Index 0  = Time
    # Index 1-28 = V1-V28
    # Index 29 = Amount
    time_raw = data[0, 0]
    amount_raw = data[0, 29]

    data[0, 0] = time_scaler.transform([[time_raw]])[0][0]
    data[0, 29] = amount_scaler.transform([[amount_raw]])[0][0]

    probability = float(model.predict_proba(data)[0][1])
    threshold = 0.15
    prediction = 1 if probability >= threshold else 0

    return {
        "prediction": int(prediction),
        "label": "FRAUD" if prediction == 1 else "LEGITIMATE",
        "fraud_probability": round(probability, 4)
    }

# Test with real fraud values
if __name__ == "__main__":
    # CORRECT ORDER: Time, V1-V28, Amount
    sample = [
        406.0,          # Time   (index 0)
        -2.312227, 1.951992, -1.609851, 3.997906,
        -0.522188, -1.426545, -2.537387, 1.391657,
        -2.770089, -2.772272, 3.202033, -2.899907,
        -0.595222, -4.289254, 0.389724, -1.140747,
        -2.830056, -0.016822, 0.416956, 0.126911,
        0.517232, -0.035049, -0.465211, 0.320198,
        0.044519, 0.17784, 0.261145, -0.143276,
        0.0             # Amount (index 29)
    ]
    result = predict(sample)
    print(result)