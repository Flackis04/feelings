"""
FastAPI application for sentiment prediction.
Production-ready API with proper error handling and logging.
"""

import os
import sys
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.data.preprocessing import TextPreprocessor, FeatureExtractor
from src.models.classifier import SentimentClassifier


# Configure logging
logger.add(
    "logs/api.log",
    rotation="500 MB",
    retention="10 days",
    level="INFO"
)


# Pydantic models for request/response
class PredictionRequest(BaseModel):
    """Request model for single prediction."""
    text: str = Field(..., min_length=1, description="Text to classify")
    
    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "This product is absolutely amazing!"}]
        }
    }


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""
    texts: List[str] = Field(..., min_length=1, description="List of texts to classify")


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    text: str
    sentiment: str
    confidence: float
    label: int


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    version: str


# Global model instances
preprocessor: Optional[TextPreprocessor] = None
feature_extractor: Optional[FeatureExtractor] = None
classifier: Optional[SentimentClassifier] = None


def load_model():
    """Load the trained model and preprocessors."""
    global preprocessor, feature_extractor, classifier
    
    model_path = os.environ.get("MODEL_PATH", "models/sentiment_model.joblib")
    vectorizer_path = os.environ.get("VECTORIZER_PATH", "models/vectorizer.joblib")
    
    try:
        # Initialize preprocessor (stateless)
        preprocessor = TextPreprocessor(remove_stopwords=True, use_stemming=False)
        
        # Load feature extractor if exists
        if os.path.exists(vectorizer_path):
            import joblib
            feature_extractor = joblib.load(vectorizer_path)
            logger.info(f"Loaded vectorizer from {vectorizer_path}")
        else:
            logger.warning(f"Vectorizer not found at {vectorizer_path}")
            feature_extractor = None
        
        # Load classifier if exists
        if os.path.exists(model_path):
            classifier = SentimentClassifier.load(model_path)
            logger.info(f"Loaded model from {model_path}")
        else:
            logger.warning(f"Model not found at {model_path}")
            classifier = None
            
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    # Startup
    logger.info("Starting up Sentiment API...")
    try:
        load_model()
    except Exception as e:
        logger.warning(f"Could not load model on startup: {e}")
    yield
    # Shutdown
    logger.info("Shutting down Sentiment API...")


# Create FastAPI app
app = FastAPI(
    title="Sentiment Analysis API",
    description="Production-ready API for sentiment classification",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def check_model_loaded():
    """Check if model is loaded and ready."""
    if classifier is None or feature_extractor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please train and save a model first."
        )


@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Sentiment Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict/batch"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for monitoring."""
    return HealthResponse(
        status="healthy",
        model_loaded=classifier is not None and feature_extractor is not None,
        version="1.0.0"
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict sentiment for a single text.
    
    Returns:
        Prediction with sentiment label and confidence score
    """
    check_model_loaded()
    
    try:
        # Preprocess
        cleaned_text = preprocessor.clean_text(request.text)
        
        # Extract features
        features = feature_extractor.transform([cleaned_text])
        
        # Predict
        prediction = classifier.predict(features)[0]
        probabilities = classifier.predict_proba(features)[0]
        confidence = float(max(probabilities))
        
        sentiment = "positive" if prediction == 1 else "negative"
        
        logger.info(f"Prediction: {sentiment} (confidence: {confidence:.3f})")
        
        return PredictionResponse(
            text=request.text,
            sentiment=sentiment,
            confidence=confidence,
            label=int(prediction)
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict sentiment for multiple texts.
    
    Returns:
        List of predictions with sentiment labels and confidence scores
    """
    check_model_loaded()
    
    try:
        # Preprocess all texts
        cleaned_texts = preprocessor.transform(request.texts)
        
        # Extract features
        features = feature_extractor.transform(cleaned_texts)
        
        # Predict
        predictions = classifier.predict(features)
        probabilities = classifier.predict_proba(features)
        
        results = []
        for i, (text, pred, probs) in enumerate(
            zip(request.texts, predictions, probabilities)
        ):
            sentiment = "positive" if pred == 1 else "negative"
            confidence = float(max(probs))
            
            results.append(PredictionResponse(
                text=text,
                sentiment=sentiment,
                confidence=confidence,
                label=int(pred)
            ))
        
        logger.info(f"Batch prediction: {len(results)} texts processed")
        
        return BatchPredictionResponse(
            predictions=results,
            count=len(results)
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
