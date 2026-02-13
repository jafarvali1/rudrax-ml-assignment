"""
Pydantic schemas for request/response validation
"""

from pydantic import BaseModel, Field
from typing import Optional


class PredictionRequest(BaseModel):
    """Request schema for prediction endpoint"""
    text: str = Field(..., min_length=1, description="News headline or article text")
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "Tesla stock surges after quarterly earnings beat expectations"
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint"""
    predicted_category: str = Field(..., description="Predicted news category")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence score")
    
    class Config:
        json_schema_extra = {
            "example": {
                "predicted_category": "Business",
                "confidence": 0.87
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check endpoint"""
    status: str
    model_loaded: bool
    message: Optional[str] = None
