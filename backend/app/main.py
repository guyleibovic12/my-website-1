from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from io import BytesIO
from typing import Optional

from .schemas import TrainRequest, ForecastRequest, BacktestRequest, TrainSummary, ForecastResponse
from .model import ForecastModelRegistry

app = FastAPI(title="Papaya Sales Forecast API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

REG = ForecastModelRegistry()
CFG = {"date_col": "date", "store_col": "store_id", "sku_col": None, "target_col": "qty"}

@app.post("/ingest")
async def ingest(file: UploadFile = File(...),
                 date_col: str="date",
                 store_col: Optional[str]="store_id",
                 sku_col: Optional[str]=None,
                 target_col: str="qty"):
    try:
        df = pd.read_csv(BytesIO(await file.read()))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    groups = REG.ingest(df, date_col, store_col, sku_col, target_col)
    CFG.update(dict(date_col=date_col, store_col=store_col, sku_col=sku_col, target_col=target_col))
    return {"groups": groups}

@app.post("/train")
def train(req: TrainRequest):
    CFG.update(dict(date_col=req.date_col, store_col=req.store_col, sku_col=req.sku_col, target_col=req.target_col))
    groups = REG.train(req.date_col, req.target_col)
    return TrainSummary(models_trained=len(groups), groups=groups)

@app.post("/forecast")
def forecast(req: ForecastRequest):
    preds = REG.forecast(req.horizon_days, req.store_id, req.sku, CFG["date_col"], CFG["target_col"])
    return ForecastResponse(predictions=preds)
