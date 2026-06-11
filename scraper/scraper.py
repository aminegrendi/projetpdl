"""
scraper.py — Multi-source price scraping engine
Pricing Intelligence System / Belhassen IT Solution & Training
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.json"
_DATA_PATH   = Path(__file__).parent.parent / "data" / "raw_prices.csv"


class ScraperConfig:
    """Load and validate settings.json."""

    def __init__(self, path: Path = _CONFIG_PATH) -> None:
        with path.open(encoding="utf-8") as fh:
            raw = json.load(fh)
        self.delay: int               = int(raw.get("delay", 2))
        self.snapshots: int           = int(raw.get("snapshots_per_target", 1))
        self.csv_path: Path           = Path(raw.get("csv_path", str(_DATA_PATH)))
        self.csv_enabled: bool        = bool(raw.get("csv_storage", True))
        self.targets: list[dict]      = raw.get("targets", [])
        self.selectors: dict          = raw.get("selectors", {})
        self.headers: dict[str, str]  = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            )
        }


class PriceScraper:
    """
    Scrape product pages from e-commerce sites configured in settings.json.

    Usage::

        scraper = PriceScraper()
        df = scraper.run()
    """

    _SKIP_FRAGMENTS = frozenset(
        [
            "contact", "mon-compte", "content/", "magasin", "livraison",
            "conditions", "paiement", "recherche", "search", "panier",
            "cart", "login", "register", "commande", "blog", "faq",
        ]
    )

    def __init__(self, config: ScraperConfig | None = None) -> None:
        self.cfg = config or ScraperConfig()

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _selectors_for(self, source: str) -> dict:
        key = source.lower()
        return self.cfg.selectors.get(key, self.cfg.selectors.get(source, {}))

    @staticmethod
    def _coerce_list(value: object) -> list[str]:
        if isinstance(value, str):
            return [value]
        if hasattr(value, "__iter__"):
            return [str(v).strip() for v in value if str(v).strip()]
        return []

    @staticmethod
    def _first_text(soup: BeautifulSoup, selectors: list[str]) -> str | None:
        for sel in selectors:
            node = soup.select_one(sel)
            if not node:
                continue
            if node.has_attr("content"):
                txt = node["content"].strip()
            else:
                txt = node.get_text(" ", strip=True)
            if txt:
                return txt
        return None

    @staticmethod
    def _parse_price(raw: str | None) -> float | None:
        if not raw:
            return None
        cleaned = raw.replace("\xa0", " ").replace(",", ".")
        m = re.search(r"\d+(?:\.\d+)?", cleaned)
        if not m:
            return None
        try:
            return float(m.group(0))
        except ValueError:
            return None

    @staticmethod
    def _same_domain(base: str, candidate: str) -> bool:
        return urlparse(base).netloc.lower() == urlparse(candidate).netloc.lower()

    def _product_links(
        self, soup: BeautifulSoup, base_url: str, limit: int = 8
    ) -> list[str]:
        seen: list[str] = []
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue
            full = urljoin(base_url, href)
            if not self._same_domain(base_url, full):
                continue
            low = full.lower()
            if any(f in low for f in self._SKIP_FRAGMENTS):
                continue
            path = urlparse(full).path.lower()
            if not (
                path.endswith(".html")
                or "recherche" in low
                or "controller=search" in low
            ):
                continue
            if full not in seen:
                seen.append(full)
            if len(seen) >= limit:
                break
        return seen

    # ------------------------------------------------------------------ #
    #  Public interface                                                    #
    # ------------------------------------------------------------------ #

    def scrape_page(self, url: str, source: str) -> dict | None:
        """Fetch one product page and return a row dict, or None on failure."""
        try:
            resp = requests.get(url, headers=self.cfg.headers, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("GET %s — %s", url, exc)
            return None

        soup = BeautifulSoup(resp.text, "html.parser")
        sels = self._selectors_for(source)

        name_raw = self._first_text(soup, self._coerce_list(sels.get("name")) or ["h1"])
        if not name_raw:
            tag = soup.find("title")
            name_raw = tag.get_text(strip=True) if tag else None

        price_raw = self._first_text(
            soup,
            self._coerce_list(sels.get("price")) or ["[itemprop='price']"],
        )
        if not price_raw:
            meta = soup.select_one(
                "meta[property='product:price:amount'], meta[name='price']"
            )
            price_raw = meta.get("content") if meta else None

        price = self._parse_price(price_raw)
        if not name_raw or price is None:
            logger.debug("Skipping %s — name=%r price=%r", url, name_raw, price_raw)
            return None

        return {
            "source":       source,
            "url":          url,
            "product_name": name_raw.strip(),
            "price":        price,
            "currency":     "TND",
            "scraped_at":   datetime.utcnow().isoformat(),
        }

    def scrape_target(self, target: dict) -> Iterator[dict]:
        """Scrape an entry URL and follow discovered product links."""
        url    = target["url"]
        source = target["source"]
        limit  = int(target.get("max_items", 8))

        logger.info("Scraping target: %s", url)
        try:
            resp = requests.get(url, headers=self.cfg.headers, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error("Cannot reach %s: %s", url, exc)
            return

        soup  = BeautifulSoup(resp.text, "html.parser")
        seen  = set()

        # Direct page
        if url.lower().endswith(".html") or "recherche" in url.lower():
            row = self.scrape_page(url, source)
            if row:
                seen.add(url)
                yield row

        for link in self._product_links(soup, url, limit):
            if link in seen:
                continue
            seen.add(link)
            row = self.scrape_page(link, source)
            if row:
                yield row
            time.sleep(self.cfg.delay)

    def run(self, targets: list[dict] | None = None) -> pd.DataFrame:
        """Run the full scraping pipeline and persist results."""
        targets = targets or self.cfg.targets
        rows: list[dict] = []

        for target in targets:
            for _ in range(self.cfg.snapshots):
                rows.extend(self.scrape_target(target))
                time.sleep(self.cfg.delay)

        df = pd.DataFrame(rows)
        if df.empty:
            logger.warning("No data collected.")
            return df

        df["scraped_at"] = pd.to_datetime(df["scraped_at"])
        if self.cfg.csv_enabled:
            self.cfg.csv_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(self.cfg.csv_path, index=False)
            logger.info("Saved %d rows → %s", len(df), self.cfg.csv_path)

        return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = PriceScraper().run()
    print(df.head(10).to_string(index=False))
