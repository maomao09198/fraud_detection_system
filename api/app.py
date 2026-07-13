# api/app.py

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
import numpy as np
import pandas as pd
import joblib
import uvicorn
import logging
from datetime import datetime
from typing import List, Dict
import json
import redis
from prometheus_fastapi_instrumentator import Instrumentator

# ============= Setup =============
app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud detection system",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============= Load Models =============
try:
    model = joblib.load('../models/fraud_model.pkl')
    scaler = joblib.load('../models/scaler.pkl')
    feature_columns = joblib.load('../models/feature_columns.pkl')
    optimal_threshold = joblib.load('../models/optimal_threshold.pkl')
    logger.info("✅ Models loaded successfully!")
except Exception as e:
    logger.error(f"❌ Failed to load models: {e}")
    raise

# Redis for caching (optional)
try:
    redis_client = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
    logger.info("✅ Redis connected")
except:
    redis_client = None
    logger.warning("⚠️ Redis not available")

# Prometheus metrics
Instrumentator().instrument(app).expose(app)

# ============= Schemas =============
class TransactionRequest(BaseModel):
    """Single transaction for prediction"""
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float
    
    @validator('Amount')
    def amount_positive(cls, v):
        if v < 0:
            raise ValueError('Amount must be positive')
        return v

class BatchRequest(BaseModel):
    transactions: List[TransactionRequest]

class PredictionResponse(BaseModel):
    transaction_id: str
    timestamp: str
    fraud_probability: float
    prediction: int  # 0 = non-fraud, 1 = fraud
    risk_level: str
    threshold_used: float
    processing_time_ms: float

class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_processed: int
    fraud_count: int

# ============= Helper Functions =============
def preprocess_transaction(tx_data: Dict) -> np.ndarray:
    """Preprocess single transaction"""
    # Convert to DataFrame
    df = pd.DataFrame([tx_data])
    
    # Feature engineering (same as training)
    engineer = FraudFeatureEngineer(df)
    df_engineered = (engineer
                    .create_time_features()
                    .create_transaction_features()
                    .create_special_features()
                    .get_features())
    
    # Ensure all required features exist
    for col in feature_columns:
        if col not in df_engineered.columns:
            df_engineered[col] = 0
    
    # Select and order features
    X = df_engineered[feature_columns].values
    
    # Scale
    X_scaled = scaler.transform(X)
    
    return X_scaled

def get_risk_level(prob: float) -> str:
    """Categorize risk level"""
    if prob >= 0.7:
        return "CRITICAL"
    elif prob >= 0.4:
        return "HIGH"
    elif prob >= 0.2:
        return "MEDIUM"
    else:
        return "LOW"

# ============= API Endpoints =============
@app.get("/")
async def root():
    return {
        "message": "Fraud Detection API",
        "version": "1.0.0",
        "status": "operational",
        "threshold": optimal_threshold
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TransactionRequest):
    """Predict fraud for a single transaction"""
    import time
    start_time = time.time()
    
    try:
        # Generate transaction ID
        tx_id = f"TX{datetime.now().strftime('%Y%m%d%H%M%S')}{np.random.randint(1000, 9999)}"
        
        # Convert to dict
        tx_dict = request.dict()
        
        # Check cache
        if redis_client:
            cache_key = json.dumps(tx_dict)
            cached_result = redis_client.get(cache_key)
            if cached_result:
                logger.info(f"✅ Cache hit for transaction {tx_id}")
                return PredictionResponse(**json.loads(cached_result))
        
        # Preprocess
        X_scaled = preprocess_transaction(tx_dict)
        
        # Predict
        prob = model.predict_proba(X_scaled)[0, 1]
        prediction = int(prob >= optimal_threshold)
        
        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000  # ms
        
        # Create response
        response = PredictionResponse(
            transaction_id=tx_id,
            timestamp=datetime.now().isoformat(),
            fraud_probability=float(prob),
            prediction=prediction,
            risk_level=get_risk_level(prob),
            threshold_used=float(optimal_threshold),
            processing_time_ms=round(processing_time, 2)
        )
        
        # Cache result
        if redis_client:
            redis_client.setex(cache_key, 300, response.json())  # 5 min cache
        
        # Log
        logger.info(f"Transaction {tx_id}: Fraud={prediction}, Prob={prob:.3f}, Time={processing_time:.2f}ms")
        
        return response
        
    except Exception as e:
        logger.error(f"Error processing transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(request: BatchRequest):
    """Predict fraud for multiple transactions"""
    results = []
    fraud_count = 0
    
    for tx in request.transactions:
        try:
            # Predict each transaction
            result = await predict(tx)
            results.append(result)
            if result.prediction == 1:
                fraud_count += 1
        except Exception as e:
            logger.error(f"Error processing batch item: {e}")
            # Continue with next transaction
    
    return BatchResponse(
        predictions=results,
        total_processed=len(results),
        fraud_count=fraud_count
    )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "threshold": optimal_threshold
    }

@app.get("/metrics/custom")
async def custom_metrics():
    """Custom business metrics"""
    return {
        "service": "fraud_detection",
        "model_version": "1.0.0",
        "threshold": optimal_threshold,
        "features_count": len(feature_columns),
        "last_retrained": "2024-01-15",
        "api_status": "active"
    }

# ============= Background Tasks =============
def log_prediction_async(tx_id: str, prediction: int, prob: float):
    """Log prediction asynchronously for auditing"""
    log_entry = {
        "transaction_id": tx_id,
        "timestamp": datetime.now().isoformat(),
        "prediction": prediction,
        "probability": prob,
        "threshold": optimal_threshold
    }
    # Write to log file or database
    with open('../logs/predictions.log', 'a') as f:
        f.write(json.dumps(log_entry) + '\n')

@app.post("/predict/async")
async def predict_async(request: TransactionRequest, background_tasks: BackgroundTasks):
    """Async prediction with background logging"""
    result = await predict(request)
    
    # Add background task
    background_tasks.add_task(
        log_prediction_async,
        result.transaction_id,
        result.prediction,
        result.fraud_probability
    )
    
    return result

# ============= Run Application =============
if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )