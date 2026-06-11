"""
ml/models.py — Machine-learning pipeline for price prediction,
               anomaly detection, and pricing recommendations.
Pricing Intelligence System / Belhassen IT Solution & Training
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).parent.parent / "models"


# ── TypedDicts for return types ──────────────────────────────────────────── #

class TrainingMetrics(TypedDict):
    mae:  float
    r2:   float
    n_samples: int


class PricingRecommendation(TypedDict):
    product:           str
    market_min:        float
    market_max:        float
    market_mean:       float
    market_median:     float
    cost_estimate:     float
    recommended_price: float
    margin_pct:        float
    strategy:          str


# ── Feature engineering ──────────────────────────────────────────────────── #

_FEATURE_COLS = [
    "day_of_week",
    "month",
    "day_of_month",
    "price_lag1",
    "price_lag2",
    "price_rolling_mean3",
]


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with time-series and lag features added."""
    out = df.copy()
    out["scraped_at"] = pd.to_datetime(out["scraped_at"])
    out = out.sort_values(["product_name", "scraped_at"])

    out["day_of_week"]  = out["scraped_at"].dt.dayofweek
    out["month"]        = out["scraped_at"].dt.month
    out["day_of_month"] = out["scraped_at"].dt.day

    grp = out.groupby("product_name")["price"]
    out["price_lag1"]          = grp.shift(1)
    out["price_lag2"]          = grp.shift(2)
    out["price_rolling_mean3"] = grp.transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )

    return out.dropna(subset=_FEATURE_COLS)


# ── Price prediction ─────────────────────────────────────────────────────── #

class PricePredictionModel:
    """
    Random-Forest regressor trained on lagged price features.

    Attributes
    ----------
    is_trained : bool
        True once :meth:`train` has completed successfully.
    feature_importances : dict[str, float] | None
        Feature importances after training, keyed by column name.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> None:
        self._rf      = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        self._scaler  = StandardScaler()
        self.is_trained = False
        self.feature_importances: dict[str, float] | None = None

    # -- training ---------------------------------------------------------- #

    def train(self, df: pd.DataFrame) -> TrainingMetrics:
        """Train the model and return evaluation metrics."""
        enriched = _engineer_features(df)
        if len(enriched) < 10:
            raise ValueError(
                f"Need at least 10 samples after feature engineering; got {len(enriched)}."
            )

        X = enriched[_FEATURE_COLS]
        y = enriched["price"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_tr_s = self._scaler.fit_transform(X_train)
        X_te_s = self._scaler.transform(X_test)

        self._rf.fit(X_tr_s, y_train)
        y_pred = self._rf.predict(X_te_s)

        mae = float(mean_absolute_error(y_test, y_pred))
        r2  = float(r2_score(y_test, y_pred))
        self.is_trained = True
        self.feature_importances = dict(zip(_FEATURE_COLS, self._rf.feature_importances_))

        logger.info("Model trained — MAE=%.2f TND  R²=%.4f  n=%d", mae, r2, len(enriched))
        return {"mae": mae, "r2": r2, "n_samples": len(enriched)}

    # -- inference --------------------------------------------------------- #

    def predict(self, features: dict[str, float]) -> float:
        """Return a predicted price for the given feature dict."""
        if not self.is_trained:
            raise RuntimeError("Call train() or load() before predict().")
        row = pd.DataFrame([features])[_FEATURE_COLS]
        return float(self._rf.predict(self._scaler.transform(row))[0])

    # -- persistence ------------------------------------------------------- #

    def save(self, directory: Path = _MODEL_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._rf,     directory / "price_model.pkl")
        joblib.dump(self._scaler, directory / "scaler.pkl")
        logger.info("Model persisted → %s", directory)

    def load(self, directory: Path = _MODEL_DIR) -> None:
        self._rf      = joblib.load(directory / "price_model.pkl")
        self._scaler  = joblib.load(directory / "scaler.pkl")
        self.is_trained = True


# ── Anomaly detection ────────────────────────────────────────────────────── #

class AnomalyDetector:
    """
    Isolation-Forest anomaly detector applied per product.

    Returns a column ``anomaly`` with values:

    * ``-1`` — anomalous price
    *  ``1`` — normal price
    *  ``0`` — not enough observations (< *min_samples*)
    """

    def __init__(
        self,
        contamination: float = 0.05,
        min_samples:   int   = 10,
        random_state:  int   = 42,
    ) -> None:
        self._contamination = contamination
        self._min_samples   = min_samples
        self._random_state  = random_state

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["anomaly"] = 0

        for product, group in out.groupby("product_name"):
            if len(group) < self._min_samples:
                continue
            X = group["price"].values.reshape(-1, 1)
            clf = IsolationForest(
                contamination=self._contamination,
                random_state=self._random_state,
            )
            labels = clf.fit_predict(X)
            out.loc[group.index, "anomaly"] = labels

        n_anomalies = (out["anomaly"] == -1).sum()
        logger.info("Anomaly detection complete — %d flagged", n_anomalies)
        return out


# ── Pricing recommender ──────────────────────────────────────────────────── #

class PricingRecommender:
    """
    Rule-based pricing recommendation engine.

    Strategy
    --------
    recommended = max(cost × (1 + margin), market_median × 0.97)
    If recommended ≤ market_mean  → strategy = "competitive"
    Otherwise                     → strategy = "premium"
    """

    def __init__(self, margin_target: float = 0.20) -> None:
        self._margin = margin_target

    def recommend(
        self,
        df:           pd.DataFrame,
        product_name: str,
        our_cost:     float,
    ) -> PricingRecommendation | dict[str, str]:
        subset = df[df["product_name"] == product_name]
        if subset.empty:
            return {"error": f"Product not found: {product_name!r}"}

        prices = subset["price"]
        market_min    = float(prices.min())
        market_max    = float(prices.max())
        market_mean   = float(prices.mean())
        market_median = float(prices.median())

        cost_floor    = our_cost * (1 + self._margin)
        competitive   = market_median * 0.97
        recommended   = round(max(cost_floor, competitive), 2)
        margin_pct    = round((recommended - our_cost) / recommended * 100, 1)
        strategy      = "competitive" if recommended <= market_mean else "premium"

        return PricingRecommendation(
            product=product_name,
            market_min=round(market_min, 2),
            market_max=round(market_max, 2),
            market_mean=round(market_mean, 2),
            market_median=round(market_median, 2),
            cost_estimate=round(our_cost, 2),
            recommended_price=recommended,
            margin_pct=margin_pct,
            strategy=strategy,
        )

    def batch_recommend(
        self,
        df:        pd.DataFrame,
        cost_map:  dict[str, float],
    ) -> list[PricingRecommendation | dict[str, str]]:
        return [self.recommend(df, name, cost) for name, cost in cost_map.items()]
