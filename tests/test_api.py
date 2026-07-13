# tests/test_api.py

import pytest
from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_single():
    # Sample transaction
    tx = {
        "V1": -1.359807, "V2": -0.072781, "V3": 2.536347,
        "V4": 1.378155, "V5": -0.338321, "V6": 0.462388,
        "V7": 0.239599, "V8": 0.098698, "V9": 0.363787,
        "V10": 0.090794, "V11": -0.551600, "V12": -0.617801,
        "V13": -0.991390, "V14": -0.311169, "V15": 1.468177,
        "V16": -0.470401, "V17": 0.207971, "V18": 0.025791,
        "V19": 0.403993, "V20": 0.251412, "V21": -0.018307,
        "V22": 0.277838, "V23": -0.110474, "V24": 0.066928,
        "V25": 0.128539, "V26": -0.189115, "V27": 0.133558,
        "V28": -0.021053, "Amount": 149.62
    }
    
    response = client.post("/predict", json=tx)
    assert response.status_code == 200
    data = response.json()
    assert "transaction_id" in data
    assert "fraud_probability" in data
    assert "prediction" in data
    assert data["prediction"] in [0, 1]

def test_batch_predict():
    # Test batch prediction
    batch = {
        "transactions": [
            {
                "V1": -1.359807, "V2": -0.072781, "V3": 2.536347,
                "V4": 1.378155, "V5": -0.338321, "V6": 0.462388,
                "V7": 0.239599, "V8": 0.098698, "V9": 0.363787,
                "V10": 0.090794, "V11": -0.551600, "V12": -0.617801,
                "V13": -0.991390, "V14": -0.311169, "V15": 1.468177,
                "V16": -0.470401, "V17": 0.207971, "V18": 0.025791,
                "V19": 0.403993, "V20": 0.251412, "V21": -0.018307,
                "V22": 0.277838, "V23": -0.110474, "V24": 0.066928,
                "V25": 0.128539, "V26": -0.189115, "V27": 0.133558,
                "V28": -0.021053, "Amount": 149.62
            }
        ]
    }
    
    response = client.post("/predict/batch", json=batch)
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert data["total_processed"] == 1

# tests/test_model.py

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
import pytest

def test_model_loading():
    try:
        model = joblib.load('models/fraud_model.pkl')
        assert model is not None
    except Exception as e:
        pytest.fail(f"Model loading failed: {e}")

def test_model_prediction():
    model = joblib.load('models/fraud_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_cols = joblib.load('models/feature_columns.pkl')
    
    # Create dummy input
    X_dummy = np.random.randn(1, len(feature_cols))
    X_scaled = scaler.transform(X_dummy)
    
    try:
        y_pred = model.predict(X_scaled)
        assert y_pred.shape == (1,)
        assert y_pred[0] in [0, 1]
    except Exception as e:
        pytest.fail(f"Prediction failed: {e}")