from pydantic import BaseModel
from typing import List, Dict, Any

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