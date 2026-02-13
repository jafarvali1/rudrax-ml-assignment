"""
FastAPI Application for News Category Classification
Provides REST API endpoints for model inference
"""

import os
import sys
from pathlib import Path
import torch
import pickle
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import logging

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from api.schemas import PredictionRequest, PredictionResponse, HealthResponse
from api.database import db

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="News Category Classification API",
    description="Predict news categories using a fine-tuned transformer model",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and tokenizer
model = None
tokenizer = None
label_mapping = None
device = None


def load_model_and_tokenizer():
    """Load the trained model, tokenizer, and label mapping"""
    global model, tokenizer, label_mapping, device
    
    model_path = "models/best_model"
    label_mapping_path = "models/label_mapping.pkl"
    
    logger.info("Loading model and tokenizer...")
    
    # Check if model exists
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Please train the model first."
        )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # Load label mapping
    with open(label_mapping_path, 'rb') as f:
        label_mapping = pickle.load(f)
    
    logger.info(f"Model loaded successfully on {device}")
    logger.info(f"Number of categories: {len(label_mapping)}")


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    try:
        load_model_and_tokenizer()
        logger.info("API startup complete")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.warning("API started but model is not loaded")


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - health check"""
    return {
        "status": "running",
        "model_loaded": model is not None,
        "message": "News Category Classification API"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "message": "Model loaded and ready" if model is not None else "Model not loaded"
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict the news category for the given text
    
    Args:
        request: PredictionRequest containing the input text
    
    Returns:
        PredictionResponse with predicted category and confidence
    """
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        # Tokenize input
        inputs = tokenizer(
            request.text,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Get prediction
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            
            # Get predicted class and confidence
            confidence, predicted_class = torch.max(probabilities, dim=-1)
            confidence = confidence.item()
            predicted_class = predicted_class.item()
        
        # Map to category name
        predicted_category = label_mapping[predicted_class]
        
        # Store in database
        db.insert_prediction(
            input_text=request.text,
            predicted_category=predicted_category,
            confidence=confidence
        )
        
        logger.info(f"Prediction: {predicted_category} (confidence: {confidence:.4f})")
        
        return PredictionResponse(
            predicted_category=predicted_category,
            confidence=round(confidence, 4)
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/stats")
async def get_stats():
    """Get database statistics"""
    try:
        stats = db.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@app.get("/recent")
async def get_recent_predictions(limit: int = 10):
    """Get recent predictions from database"""
    try:
        predictions = db.get_recent_predictions(limit=limit)
        return {"predictions": predictions}
    except Exception as e:
        logger.error(f"Error getting recent predictions: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get predictions: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
