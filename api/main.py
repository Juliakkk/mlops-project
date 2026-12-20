import os
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ALL_FEATURES, NUMERIC_FEATURES
from src.pipeline import load_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_pipeline(os.getenv("MODEL_PATH", "/models/model.pkl"))
    yield


app = FastAPI(title="Airbnb London price API", lifespan=lifespan)


class PredictRequest(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: Optional[float] = Field(default=None, ge=0)  # в данных бывают пропуски
    bedrooms: Optional[float] = Field(default=None, ge=0)
    beds: Optional[float] = Field(default=None, ge=0)
    minimum_nights: int = Field(ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictResponse(BaseModel):
    predicted_price: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    X = pd.DataFrame([request.model_dump()])[ALL_FEATURES]
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].astype(float)  # None -> NaN, их заполнит imputer
    return PredictResponse(predicted_price=float(model.predict(X)[0]))
