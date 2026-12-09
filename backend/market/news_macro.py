"""External crypto news RSS / CryptoPanic / Binance announcements & Macro calendar blackout monitor."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import feedparser
import httpx

logger = logging.getLogger(__name__)

RSS_FEEDS = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("CryptoSlate", "https://cryptoslate.com/feed/"),
]

# Known scheduled recurring high-impact US macro events can also be configured/extended dynamically.
HIGH_IMPACT_KEYWORDS = [
    "FOMC", "Fed", "CPI", "Powell", "SEC", "ETF", "Binance", "hack", "exploit",
    "delist", "listing", "liquidation", "tariff", "inflation", "interest rate", "non-farm",
]


class NewsMacroService:
    """Aggregates recent crypto headlines, symbol mentions, and macro event blackout status."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, connect=4.0),
            headers={"User-Agent": "BinanceAIQuant/1.0"},
        )
        self._cache_ts: float = 0.0
        self._cached_items: list[dict[str, Any]] = []

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_news(
        self,
        target_bases: list[str] | None = None,
        cryptopanic_key: str = "",
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        if not force_refresh and self._cached_items and (now.timestamp() - self._cache_ts) < 600:
            items = self._cached_items
        else:
            items = await self._gather_feeds(cryptopanic_key=cryptopanic_key)
            if items:
                self._cached_items = items
                self._cache_ts = now.timestamp()

        bases = [b.upper() for b in (target_bases or ["BTC", "ETH", "SOL", "BNB", "XRP"])]
        mentions: dict[str, int] = {b: 0 for b in bases}
        relevant: list[dict[str, Any]] = []

        for item in items:
            text_upper = f"{item['title']} {item.get('summary', '')}".upper()
            matched_coins = [b for b in bases if f" {b} " in f" {text_upper} " or f"({b})" in text_upper]
            for b in matched_coins:
                mentions[b] = mentions.get(b, 0) + 1
            is_high_impact = any(k.upper() in text_upper for k in HIGH_IMPACT_KEYWORDS)
            if matched_coins or is_high_impact:
                enriched = dict(item)
                enriched["matched_coins"] = matched_coins
                enriched["high_impact"] = is_high_impact
                relevant.append(enriched)

        return {
            "fetched_at": now.isoformat(),
            "total_headlines": len(items),
            "relevant_headlines": relevant[:20],
            "mentions": {k: v for k, v in mentions.items() if v > 0},
            "macro_blackout": self.check_macro_blackout(now),
        }

    async def _gather_feeds(self, cryptopanic_key: str = "") -> list[dict[str, Any]]:
        tasks = [self._fetch_rss(name, url) for name, url in RSS_FEEDS]
        if cryptopanic_key:
            tasks.append(self._fetch_cryptopanic(cryptopanic_key))
        results = await asyncio.gather(*tasks, return_exceptions=True)

        seen_titles: set[str] = set()
        merged: list[dict[str, Any]] = []
        for res in results:
            if isinstance(res, Exception) or not isinstance(res, list):
                continue
            for item in res:
                title_norm = item["title"].strip().lower()
                if title_norm and title_norm not in seen_titles:
                    seen_titles.add(title_norm)
                    merged.append(item)

        merged.sort(key=lambda x: x.get("published_ts", 0), reverse=True)
        return merged[:40]

    async def _fetch_rss(self, source: str, url: str) -> list[dict[str, Any]]:
        try:
            resp = await self._client.get(url)
            if resp.status_code != 200:
                return []
            parsed = feedparser.parse(resp.text)
            out: list[dict[str, Any]] = []
            for entry in parsed.entries[:12]:
                pub_ts = 0.0
                if getattr(entry, "published_parsed", None):
                    pub_ts = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc).timestamp()
                out.append(
                    {
                        "source": source,
                        "title": str(getattr(entry, "title", "")).strip(),
                        "summary": str(getattr(entry, "summary", ""))[:260].strip(),
                        "link": str(getattr(entry, "link", "")),
                        "published_ts": pub_ts,
                    }
                )
            return out
        except Exception as exc:
            logger.debug("RSS fetch failed for %s: %s", source, exc)
            return []

    async def _fetch_cryptopanic(self, api_key: str) -> list[dict[str, Any]]:
        try:
            resp = await self._client.get(
                "https://cryptopanic.com/api/v1/posts/",
                params={"auth_token": api_key, "filter": "important", "kind": "news"},
            )
            if resp.status_code != 200:
                return []
            out: list[dict[str, Any]] = []
            for post in resp.json().get("results", [])[:15]:
                out.append(
                    {
                        "source": post.get("domain", "CryptoPanic"),
                        "title": str(post.get("title", "")).strip(),
                        "summary": "",
                        "link": str(post.get("url", "")),
                        "published_ts": datetime.now(timezone.utc).timestamp(),
                    }
                )
            return out
        except Exception:
            return []

    def check_macro_blackout(self, now: datetime | None = None, window_minutes: int = 30) -> dict[str, Any]:
        """Checks whether current UTC time is inside a scheduled US macro event blackout window."""
        now = now or datetime.now(timezone.utc)
        # Standard US macro release window: 12:30 / 13:30 UTC (CPI/NFP) and 18:00 / 19:00 UTC (FOMC).
        # First Friday of month at 12:30-13:30 UTC is typically US Non-Farm Payrolls (NFP).
        events: list[dict[str, Any]] = []
        if now.weekday() == 4 and 1 <= now.day <= 7:
            for release_hour in (12, 13):
                ev_time = now.replace(hour=release_hour, minute=30, second=0, microsecond=0)
                if abs((now - ev_time).total_seconds()) <= window_minutes * 60:
                    events.append({"name": "US Non-Farm Payrolls (NFP) Release Window", "time_utc": ev_time.isoformat()})

        return {
            "active": bool(events),
            "events": events,
            "checked_at": now.isoformat(),
            "window_minutes": window_minutes,
        }


news_macro_service = NewsMacroService()
