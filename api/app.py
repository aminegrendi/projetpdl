"""
api/app.py — REST API for the Pricing Intelligence System
FastAPI + Uvicorn / Belhassen IT Solution & Training

Run:
    uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Local imports (run from project root)
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from alerts.alert_system import PriceAlertSystem
from ml.models import AnomalyDetector, PricePredictionModel, PricingRecommender
from scraper.scraper import PriceScraper, ScraperConfig

logger = logging.getLogger(__name__)

# ── App ──────────────────────────────────────────────────────────────────── #

app = FastAPI(
    title="Pricing Intelligence API",
    description=(
        "Competitive price monitoring, ML-based prediction, anomaly detection "
        "and pricing recommendations for the Tunisian IT market."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Singleton state ───────────────────────────────────────────────────────── #

_cfg      = ScraperConfig()
_scraper  = PriceScraper(config=_cfg)
_model    = PricePredictionModel()
_detector = AnomalyDetector()
_rec      = PricingRecommender(margin_target=0.20)
_alerts   = PriceAlertSystem()

_cache_df:    pd.DataFrame | None = None
_cache_ts:    str | None          = None


def _load_df(refresh: bool = False) -> pd.DataFrame:
    global _cache_df, _cache_ts
    if _cache_df is not None and not refresh:
        return _cache_df
    path = _cfg.csv_path
    if path.exists():
        df = pd.read_csv(path)
        if not df.empty:
            df["scraped_at"] = pd.to_datetime(df["scraped_at"])
            _cache_df = df
            _cache_ts = datetime.utcnow().isoformat()
            return df
    raise HTTPException(status_code=404, detail="No data. Run /scrape first.")


# ── Pydantic schemas ─────────────────────────────────────────────────────── #

class ScrapeRequest(BaseModel):
    url:               str
    source:            str
    discover_products: bool = True
    max_items:         int  = Field(default=8, ge=1, le=50)


class RecommendRequest(BaseModel):
    product_name: str
    our_cost:     float = Field(gt=0)


class AlertRequest(BaseModel):
    our_prices: dict[str, float]


class PredictRequest(BaseModel):
    day_of_week:        int   = Field(ge=0, le=6)
    month:              int   = Field(ge=1, le=12)
    day_of_month:       int   = Field(ge=1, le=31)
    price_lag1:         float = Field(gt=0)
    price_lag2:         float = Field(gt=0)
    price_rolling_mean3:float = Field(gt=0)


# ── Routes ────────────────────────────────────────────────────────────────── #

@app.get("/", tags=["Meta"])
def root():
    return {
        "service": "Pricing Intelligence API",
        "version": "1.0.0",
        "organization": "Belhassen IT Solution & Training",
        "status": "operational",
        "docs": "/docs",
    }


@app.get("/health", tags=["Meta"])
def health():
    return {
        "status":       "healthy",
        "timestamp":    datetime.utcnow().isoformat(),
        "model_ready":  _model.is_trained,
        "data_cached":  _cache_df is not None,
        "last_refresh": _cache_ts,
    }


@app.post("/scrape", tags=["Data"])
def scrape(req: ScrapeRequest):
    """Scrape a target URL and return collected rows."""
    target = {"url": req.url, "source": req.source, "max_items": req.max_items}
    rows   = list(_scraper.scrape_target(target))
    if not rows:
        raise HTTPException(status_code=400, detail="No data extracted from the URL.")
    return {
        "records":   len(rows),
        "data":      rows,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/refresh", tags=["Data"])
def refresh():
    """Re-scrape all configured targets and refresh the cache."""
    global _cache_df, _cache_ts
    df = _scraper.run()
    if df.empty:
        raise HTTPException(status_code=503, detail="Scraping returned no data.")
    _cache_df = df
    _cache_ts = datetime.utcnow().isoformat()
    return {"records": len(df), "sources": int(df["source"].nunique()), "timestamp": _cache_ts}


@app.post("/train", tags=["ML"])
def train_model():
    """Train (or re-train) the RandomForest price predictor."""
    df      = _load_df()
    metrics = _model.train(df)
    _model.save()
    return {"metrics": metrics, "timestamp": datetime.utcnow().isoformat()}


@app.post("/predict", tags=["ML"])
def predict(req: PredictRequest):
    """Predict a price from manually supplied time-series features."""
    if not _model.is_trained:
        raise HTTPException(status_code=400, detail="Model not trained. Call POST /train first.")
    prediction = _model.predict(req.model_dump())
    return {
        "predicted_price_tnd": round(prediction, 2),
        "features":            req.model_dump(),
        "timestamp":           datetime.utcnow().isoformat(),
    }


@app.post("/anomalies", tags=["ML"])
def detect_anomalies():
    """Detect anomalous prices in the current dataset."""
    df  = _load_df()
    out = _detector.detect(df)
    anomalies = out[out["anomaly"] == -1][["product_name", "price", "source", "scraped_at"]]
    return {
        "total_records":   len(out),
        "anomaly_count":   len(anomalies),
        "anomalies":       anomalies.head(20).to_dict("records"),
        "timestamp":       datetime.utcnow().isoformat(),
    }


@app.post("/recommend", tags=["Pricing"])
def recommend(req: RecommendRequest):
    """Return an optimal price recommendation for a given product and cost."""
    df  = _load_df()
    rec = _rec.recommend(df, req.product_name, req.our_cost)
    if "error" in rec:
        raise HTTPException(status_code=404, detail=rec["error"])
    return {"recommendation": rec, "timestamp": datetime.utcnow().isoformat()}


@app.post("/alerts", tags=["Pricing"])
def check_alerts(req: AlertRequest):
    """Check competitiveness of our prices against market data."""
    df      = _load_df()
    records = _alerts.run_checks(df, req.our_prices)
    return {
        "total_checked": len(records),
        "triggered":     sum(1 for r in records if r.triggered),
        "alerts":        [r.to_dict() for r in records],
        "timestamp":     datetime.utcnow().isoformat(),
    }


@app.get("/stats", tags=["Data"])
def stats():
    """Global statistics on the current dataset."""
    df = _load_df()
    return {
        "records":       len(df),
        "products":      int(df["product_name"].nunique()),
        "sources":       int(df["source"].nunique()),
        "price": {
            "min":    round(float(df["price"].min()), 2),
            "max":    round(float(df["price"].max()), 2),
            "mean":   round(float(df["price"].mean()), 2),
            "median": round(float(df["price"].median()), 2),
            "std":    round(float(df["price"].std()), 2),
        },
        "date_range": {
            "from": str(df["scraped_at"].min()),
            "to":   str(df["scraped_at"].max()),
        },
    }


@app.get("/products", tags=["Data"])
def list_products(
    source: str | None = Query(default=None),
    limit:  int        = Query(default=50, ge=1, le=500),
):
    """List unique products, optionally filtered by source."""
    df = _load_df()
    if source:
        df = df[df["source"].str.lower() == source.lower()]
    summary = (
        df.groupby("product_name")
        .agg(price_mean=("price", "mean"), price_min=("price", "min"),
             price_max=("price", "max"), count=("price", "count"),
             source=("source", "first"))
        .reset_index()
        .sort_values("price_mean", ascending=False)
        .head(limit)
    )
    return {"products": summary.to_dict("records")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
