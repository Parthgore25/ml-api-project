from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import numpy as np
import logging

from app.models import IrisFeatures, PredictionResponse, HealthResponse
from app.ml_model import ml_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    logger.info("Starting up... Loading ML model")
    ml_model.load_model()
    yield
    logger.info("Shutting down...")

app = FastAPI(
    title="ML Inference API",
    description="FastAPI-based ML model serving for Iris classification",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API and model health status"""
    return HealthResponse(
        status="healthy",
        model_loaded=ml_model.model is not None,
        version=ml_model.version
    )

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(features: IrisFeatures):
    """Perform a single prediction"""
    try:
        input_data = np.array([[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width
        ]])
        
        result = ml_model.predict(input_data)
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))