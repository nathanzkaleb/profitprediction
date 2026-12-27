"""FastAPI prediction service."""
import datetime as dt
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_date: dt.date
    product_name: str
    category: str
    region: str
    quantity: int = Field(gt=0, le=1_000_000)
    sales: float = Field(gt=0, le=1_000_000_000, allow_inf_nan=False)


@asynccontextmanager
async def lifespan(app):
    # Only load model files you built yourself: joblib can execute code.
    app.state.bundle = joblib.load(os.getenv("MODEL_PATH", "models/model.joblib"))
    yield


app = FastAPI(title="E-commerce profit prediction", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/options")
def options(request: Request):
    b = request.app.state.bundle
    return {"products": b["products"], "regions": b["regions"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(order: Order, request: Request):
    b = request.app.state.bundle
    if order.product_name not in b["products"]:
        raise HTTPException(422, f"Unknown product_name. Known: {sorted(b['products'])}")
    if order.category != b["products"][order.product_name]:
        raise HTTPException(422, "category does not match product_name")
    if order.region not in b["regions"]:
        raise HTTPException(422, f"Unknown region. Known: {b['regions']}")
    row = pd.DataFrame([{
        "Order Date": order.order_date, "Product Name": order.product_name,
        "Category": order.category, "Region": order.region,
        "Quantity": order.quantity, "Sales": order.sales}])
    warnings = [f"{k.lower()} is outside the training range"
                for k, v in (("Sales", order.sales), ("Quantity", order.quantity))
                if not b["ranges"][k][0] <= v <= b["ranges"][k][1]]
    return {"predicted_profit": round(float(b["model"].predict(row)[0]), 2), "warnings": warnings}
