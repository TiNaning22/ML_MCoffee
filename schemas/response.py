from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any

class FavoriteMenuItem(BaseModel):
    id: int
    name: str
    category: str
    total_sold: int
    revenue: float
    percentage:  float

class FavoriteMenuResponse(BaseModel):
    success: bool
    message: str
    period: Dict[str, str]
    data: List[FavoriteMenuItem]

class PurchasePatternItem(BaseModel):
    product_1: str
    product_2: str
    frequency: int
    support: float
    confidence: float
    lift: float
    best_time: str

class PurchasePatternResponse(BaseModel):
    success: bool
    message: str
    period: Dict[str, str]
    bundling_recommendations: List[PurchasePatternItem]
    peak_hours: Dict[str, int]

class SalesForecastItem(BaseModel):
    date: str
    predicted_quantity: float
    confidence_interval_lower: float
    confidence_interval_upper: float

class SalesForecastResponse(BaseModel):
    success: bool
    message: str
    product_name: str
    forecast_period: int
    unit:  str
    data: List[SalesForecastItem]

class FaceRegisterRequest(BaseModel):
    """Request schema untuk register wajah"""
    user_id: int = Field(..., description="ID user dari database Laravel")
    image: str = Field(..., description="Base64 encoded image dari webcam/upload")
    
    class Config:
        json_schema_extra = {
            "example": {
                "user_id": 1,
                "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
            }
        }

class FaceAuthRequest(BaseModel):
    """Request schema untuk autentikasi wajah"""
    image: str = Field(..., description="Base64 encoded image dari webcam")
    tolerance: float = Field(
        default=0.6, 
        ge=0.0, 
        le=1.0,
        description="Tolerance untuk face matching (0.0-1.0, lower = stricter)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
                "tolerance": 0.6
            }
        }

class FaceDeleteRequest(BaseModel):
    """Request schema untuk delete face encoding"""
    user_id: int = Field(..., description="ID user yang akan dihapus face encoding-nya")
    
    class Config:
        json_schema_extra = {
            "example": {
                "user_id": 1
            }
        }