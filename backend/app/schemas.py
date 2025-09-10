from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

class TrainRequest(BaseModel):
    date_col: str = Field(default="date")
    store_col: str = Field(default="store_id")
    sku_col: Optional[str] = Field(default=None)
    target_col: str = Field(default="qty")
    group_by_sku: bool = Field(default=False)

class ForecastRequest(BaseModel):
    horizon_days: int = Field(default=14, ge=1, le=365)
    store_id: Optional[str] = None
    sku: Optional[str] = None

class BacktestRequest(BaseModel):
    test_days: int = Field(default=28, ge=7, le=180)
    store_id: Optional[str] = None
    sku: Optional[str] = None

class TrainSummary(BaseModel):
    models_trained: int
    groups: List[str]

class ForecastResponse(BaseModel):
    predictions: List[Dict[str, Any]]
