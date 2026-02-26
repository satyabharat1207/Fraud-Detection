# 🛡️ Credit Card Fraud Detection System

An end-to-end Machine Learning project that detects fraudulent credit card transactions in real-time.

## 🚀 Live Demo
- API: `http://your-ec2-ip:8000/docs`
- Dashboard: `http://your-ec2-ip:8501`

## 🛠️ Tech Stack
| Layer | Technology |
|-------|-----------|
| ML Model | XGBoost |
| API | FastAPI |
| Frontend | Streamlit |
| Container | Docker |
| Cloud | AWS EC2 |

## 📊 Model Performance
- **ROC-AUC:** 97.6%
- **Recall:** 86%
- **Dataset:** 284,807 transactions

## 📁 Project Structure
```
fraud-detection/
├── app/
│   └── main.py          ← FastAPI
├── src/
│   ├── train.py         ← Model training
│   ├── predict.py       ← Prediction logic
│   └── utils.py         ← Helper functions
├── model/
│   ├── fraud_model.pkl
│   ├── amount_scaler.pkl
│   └── time_scaler.pkl
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_training.ipynb
├── dashboard.py         ← Streamlit UI
├── Dockerfile
└── requirements.txt
```

## ⚙️ How to Run

### Local:
```bash
# Install dependencies
pip install -r requirements.txt

# Train model
cd src
python train.py

# Start API
uvicorn app.main:app --reload

# Start Dashboard
streamlit run dashboard.py
```

### Docker:
```bash
docker build -t fraud-detection .
docker run -d -p 8000:8000 fraud-detection
```

## 🔍 API Usage
```json
POST /predict
{
  "features": [406.0, -2.31, 1.95, ...]
}

Response:
{
  "prediction": 1,
  "label": "FRAUD",
  "fraud_probability": 0.999
}
```

## 👨‍💻 Author
- GitHub: satyabharat1207