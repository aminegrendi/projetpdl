"""
main.py — Pricing Intelligence System — Pipeline orchestrator
Belhassen IT Solution & Training / PFE 2026

Usage
-----
Interactive menu:   python main.py
Full pipeline auto: python main.py auto
Dashboard only:     python main.py dashboard
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from alerts.alert_system import PriceAlertSystem
from ml.models import AnomalyDetector, PricePredictionModel, PricingRecommender
from scraper.scraper import PriceScraper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-22s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler("logs/pricing_system.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ── Directory bootstrap ──────────────────────────────────────────────────── #

for _d in ("data", "models", "logs"):
    Path(_d).mkdir(exist_ok=True)


# ── Pipeline ─────────────────────────────────────────────────────────────── #

def run_pipeline() -> dict:
    sep = "=" * 64
    logger.info(sep)
    logger.info("  PRICING INTELLIGENCE SYSTEM — full pipeline")
    logger.info(sep)

    scraper = PriceScraper()

    # ── Step 1: Data collection ─────────────────────────────────────────── #
    logger.info("[1/5] Scraping market data …")
    csv_path = scraper.cfg.csv_path
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df["scraped_at"] = pd.to_datetime(df["scraped_at"])
        logger.info("      Loaded from cache: %d rows", len(df))
    else:
        df = scraper.run()
        if df.empty:
            logger.error("No data scraped. Check targets in config/settings.json.")
            return {"status": "error", "detail": "Empty dataset"}

    logger.info("      Products : %d unique", df["product_name"].nunique())
    logger.info("      Sources  : %d", df["source"].nunique())
    logger.info("      Records  : %d", len(df))

    # ── Step 2: ML training ─────────────────────────────────────────────── #
    logger.info("[2/5] Training RandomForest price predictor …")
    model   = PricePredictionModel()
    try:
        metrics = model.train(df)
        model.save()
        logger.info("      MAE = %.2f TND   R² = %.4f", metrics["mae"], metrics["r2"])
    except ValueError as exc:
        logger.warning("      Skipping training: %s", exc)
        metrics = {}

    # ── Step 3: Anomaly detection ────────────────────────────────────────── #
    logger.info("[3/5] Running anomaly detection …")
    detector  = AnomalyDetector(contamination=0.05, min_samples=10)
    df_tagged = detector.detect(df)
    n_anom    = int((df_tagged["anomaly"] == -1).sum())
    logger.info("      Anomalies flagged: %d", n_anom)

    # ── Step 4: Pricing recommendations ─────────────────────────────────── #
    logger.info("[4/5] Generating pricing recommendations …")
    recommender   = PricingRecommender(margin_target=0.20)
    top_products  = df["product_name"].dropna().unique()[:5].tolist()
    recommendations: dict = {}

    for pname in top_products:
        cost = round(float(df.loc[df["product_name"] == pname, "price"].min() * 0.75), 2)
        rec  = recommender.recommend(df, pname, cost)
        if "error" not in rec:
            recommendations[pname] = rec
            logger.info(
                "      %-42s → %.2f TND (%s)",
                pname[:42], rec["recommended_price"], rec["strategy"],
            )

    # ── Step 5: Alert checks ─────────────────────────────────────────────── #
    logger.info("[5/5] Checking price alerts …")
    alert_sys  = PriceAlertSystem()
    our_prices = {k: v["recommended_price"] for k, v in recommendations.items()}
    alerts     = alert_sys.run_checks(df_tagged, our_prices)
    if alerts:
        alert_sys.export_log()
    logger.info("      Alerts triggered: %d", sum(1 for a in alerts if a.triggered))

    # ── Summary ──────────────────────────────────────────────────────────── #
    logger.info(sep)
    logger.info("  Pipeline complete.")
    logger.info("  Dashboard : python -m http.server 8080 (open templates/index.html)")
    logger.info("  REST API  : uvicorn api.app:app --reload --port 8000")
    logger.info(sep)

    return {
        "status":          "ok",
        "records":         len(df),
        "metrics":         metrics,
        "anomalies":       n_anom,
        "recommendations": len(recommendations),
        "alerts":          len([a for a in alerts if a.triggered]),
    }


# ── Interactive menu ─────────────────────────────────────────────────────── #

def interactive_menu() -> None:
    scraper  = PriceScraper()
    csv_path = scraper.cfg.csv_path

    while True:
        print()
        print("=" * 54)
        print("  PRICING INTELLIGENCE SYSTEM")
        print("=" * 54)
        print("  1  Run full pipeline")
        print("  2  Open dashboard  (templates/index.html)")
        print("  3  Start REST API  (port 8000)")
        print("  4  Statistics")
        print("  5  Detect anomalies")
        print("  6  Price recommendation")
        print("  7  Exit")
        print("=" * 54)
        choice = input("  Choice: ").strip()

        if choice == "1":
            run_pipeline()

        elif choice == "2":
            path = Path("templates/index.html").resolve()
            print(f"\n  Open in browser: file://{path}")
            if os.name == "nt":
                os.startfile(str(path))
            else:
                os.system(f"open '{path}' 2>/dev/null || xdg-open '{path}' 2>/dev/null")

        elif choice == "3":
            print("\n  Starting FastAPI on http://localhost:8000/docs")
            os.system("uvicorn api.app:app --reload --host 0.0.0.0 --port 8000")

        elif choice == "4":
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                print(f"\n  Records  : {len(df)}")
                print(f"  Products : {df['product_name'].nunique()}")
                print(f"  Sources  : {df['source'].nunique()}")
                print(f"  Price min: {df['price'].min():.2f} TND")
                print(f"  Price max: {df['price'].max():.2f} TND")
                print(f"  Price avg: {df['price'].mean():.2f} TND")
            else:
                print("  No data — run option 1 first.")

        elif choice == "5":
            if csv_path.exists():
                df      = pd.read_csv(csv_path)
                df_out  = AnomalyDetector().detect(df)
                n       = int((df_out["anomaly"] == -1).sum())
                print(f"\n  Anomalies detected: {n}")
            else:
                print("  No data — run option 1 first.")

        elif choice == "6":
            pname = input("  Product name: ").strip()
            cost  = float(input("  Our cost (TND): ").strip())
            if csv_path.exists():
                df  = pd.read_csv(csv_path)
                rec = PricingRecommender().recommend(df, pname, cost)
                print(f"\n  Recommendation: {rec}")
            else:
                print("  No data — run option 1 first.")

        elif choice == "7":
            print("\n  Goodbye.")
            break
        else:
            print("  Invalid choice.")


# ── Entry point ───────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    if len(sys.argv) > 1:
        cmd = sys.argv[1].lower()
        if cmd == "auto":
            run_pipeline()
        elif cmd == "dashboard":
            path = Path("templates/index.html").resolve()
            print(f"Open: file://{path}")
        else:
            print(f"Unknown command: {cmd!r}")
            sys.exit(1)
    else:
        try:
            interactive_menu()
        except KeyboardInterrupt:
            print("\n\n  Interrupted.")
