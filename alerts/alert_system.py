"""
alerts/alert_system.py — Competitive price monitoring and alerting
Pricing Intelligence System / Belhassen IT Solution & Training
"""

from __future__ import annotations

import json
import logging
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_CONFIG_PATH  = Path(__file__).parent.parent / "config" / "settings.json"
_ALERTS_LOG   = Path(__file__).parent.parent / "data" / "alerts_log.csv"


class AlertRecord:
    """Immutable result of a single competitiveness check."""

    __slots__ = (
        "product", "our_price", "market_min", "market_mean",
        "deviation_pct", "status", "triggered", "checked_at",
    )

    def __init__(
        self,
        product:       str,
        our_price:     float,
        market_min:    float,
        market_mean:   float,
        deviation_pct: float,
        status:        str,
        triggered:     bool,
    ) -> None:
        self.product       = product
        self.our_price     = our_price
        self.market_min    = market_min
        self.market_mean   = market_mean
        self.deviation_pct = deviation_pct
        self.status        = status
        self.triggered     = triggered
        self.checked_at    = datetime.utcnow().isoformat()

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}


class PriceAlertSystem:
    """
    Monitor our prices against market data and raise alerts when we
    are significantly above or below competitors.

    Parameters
    ----------
    threshold : float
        Fraction (e.g. 0.10 = 10 %) above the lowest competitor price
        that triggers a "non_competitive" alert.
    floor_ratio : float
        Fraction below the market minimum that triggers a "too_low" alert.
    """

    def __init__(
        self,
        threshold:   float = 0.10,
        floor_ratio: float = 0.85,
    ) -> None:
        self._threshold   = threshold
        self._floor_ratio = floor_ratio
        self._history: list[AlertRecord] = []

        try:
            cfg_path = _CONFIG_PATH
            with cfg_path.open(encoding="utf-8") as fh:
                raw = json.load(fh)
            self._smtp = raw.get("smtp", {})
            self._threshold = float(raw.get("alert_threshold", self._threshold))
        except (FileNotFoundError, KeyError, ValueError):
            self._smtp = {}

    # ------------------------------------------------------------------ #

    def check(
        self,
        product:   str,
        our_price: float,
        market:    pd.Series,
    ) -> AlertRecord:
        """Evaluate one product and return an :class:`AlertRecord`."""
        mmin  = float(market.min())
        mmean = float(market.mean())
        dev   = (our_price - mmean) / mmean if mmean else 0.0

        if our_price > mmin * (1 + self._threshold):
            status = "non_competitive"
        elif our_price < mmin * self._floor_ratio:
            status = "too_low"
        else:
            status = "competitive"

        triggered = status != "competitive"
        rec = AlertRecord(
            product=product,
            our_price=round(our_price, 2),
            market_min=round(mmin, 2),
            market_mean=round(mmean, 2),
            deviation_pct=round(dev * 100, 1),
            status=status,
            triggered=triggered,
        )
        if triggered:
            logger.warning(
                "ALERT [%s] price=%.2f status=%s deviation=%.1f%%",
                product, our_price, status, rec.deviation_pct,
            )
        return rec

    def run_checks(
        self,
        df:         pd.DataFrame,
        our_prices: dict[str, float],
    ) -> list[AlertRecord]:
        """Run checks for all products in *our_prices*."""
        results: list[AlertRecord] = []
        for product, price in our_prices.items():
            market = df.loc[df["product_name"] == product, "price"]
            if market.empty:
                logger.debug("No market data for %r, skipping.", product)
                continue
            rec = self.check(product, price, market)
            results.append(rec)
        self._history.extend(results)
        return results

    # ------------------------------------------------------------------ #
    #  Persistence & notifications                                         #
    # ------------------------------------------------------------------ #

    def export_log(self, path: Path = _ALERTS_LOG) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([r.to_dict() for r in self._history]).to_csv(path, index=False)
        logger.info("Alert log exported → %s", path)

    def send_email(
        self,
        alerts:    list[AlertRecord],
        recipient: str,
    ) -> None:
        """Send an HTML e-mail summary of triggered alerts via SMTP."""
        if not alerts or not self._smtp.get("enabled"):
            return

        triggered = [a for a in alerts if a.triggered]
        if not triggered:
            return

        subject = f"[PricingAlert] {len(triggered)} product(s) need attention"
        body = (
            "<h2 style='font-family:monospace'>Pricing Intelligence — Alert Summary</h2>"
            "<table border='0' cellpadding='6' style='border-collapse:collapse;"
            "font-family:monospace;font-size:13px'>"
            "<tr style='background:#1e293b;color:#e2e8f0'>"
            "<th>Product</th><th>Our price</th>"
            "<th>Market mean</th><th>Deviation</th><th>Status</th></tr>"
        )
        for a in triggered:
            color = "#ef4444" if a.status == "non_competitive" else "#f59e0b"
            body += (
                f"<tr><td>{a.product}</td>"
                f"<td>{a.our_price} TND</td>"
                f"<td>{a.market_mean} TND</td>"
                f"<td>{a.deviation_pct}%</td>"
                f"<td style='color:{color};font-weight:600'>{a.status}</td></tr>"
            )
        body += "</table>"

        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = self._smtp["user"]
        msg["To"]      = recipient
        msg.attach(MIMEText(body, "html"))

        try:
            with smtplib.SMTP(self._smtp["host"], int(self._smtp["port"])) as srv:
                srv.starttls()
                srv.login(self._smtp["user"], self._smtp["password"])
                srv.sendmail(self._smtp["user"], recipient, msg.as_string())
            logger.info("Alert e-mail sent → %s", recipient)
        except smtplib.SMTPException as exc:
            logger.error("SMTP failed: %s", exc)
