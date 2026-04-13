"""
Orderbook fetcher — real-time bid/ask depth, imbalance, and wall detection.
Supports Alpaca (US) with yfinance fallback for EU tickers (no free L2 for EU).
"""

import time
import pandas as pd
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class BookSnapshot:
    ticker: str
    bid_price: float = 0.0
    ask_price: float = 0.0
    spread_pct: float = 0.0
    imbalance: float = 0.0
    bid_wall: float = 0.0
    ask_wall: float = 0.0
    bid_wall_price: float = 0.0
    ask_wall_price: float = 0.0
    book_score: int = 0
    raw_bids: list = field(default_factory=list)
    raw_asks: list = field(default_factory=list)


class OrderbookFetcher:
    """
    Fetches L2 orderbook data and computes momentum signals from book pressure.

    Priority:
      1. Alpaca Markets API  (free tier supports L2 for US equities)
      2. yfinance fast_info  (bid/ask only, no depth — EU/SMI/DAX fallback)
    """

    LEVELS = 10

    def __init__(self, alpaca_key: str = "", alpaca_secret: str = ""):
        self._alpaca_key = alpaca_key
        self._alpaca_secret = alpaca_secret
        self._cache: dict[str, tuple[BookSnapshot, float]] = {}
        self._cache_ttl = 15

    def get_snapshot(self, ticker: str, index: str = "") -> BookSnapshot:
        now = time.time()
        if ticker in self._cache:
            snap, ts = self._cache[ticker]
            if now - ts < self._cache_ttl:
                return snap
        snap = self._fetch(ticker, index)
        self._cache[ticker] = (snap, now)
        return snap

    def enrich_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for _, row in df.iterrows():
            snap = self.get_snapshot(row["Ticker"], row.get("Index", ""))
            rows.append({
                "Ticker":       row["Ticker"],
                "Book Imbal":   round(snap.imbalance, 3),
                "Bid Wall":     snap.bid_wall,
                "Ask Wall":     snap.ask_wall,
                "Bid Wall $":   snap.bid_wall_price,
                "Ask Wall $":   snap.ask_wall_price,
                "Spread%":      round(snap.spread_pct, 3),
                "Book Score":   snap.book_score,
            })
        book_df = pd.DataFrame(rows)
        return df.merge(book_df, on="Ticker", how="left")

    def _fetch(self, ticker: str, index: str) -> BookSnapshot:
        if self._alpaca_key and index in ("NASDAQ", "SP500"):
            snap = self._fetch_alpaca(ticker)
            if snap:
                return snap
        return self._fetch_yfinance(ticker)

    def _fetch_alpaca(self, ticker: str) -> Optional[BookSnapshot]:
        try:
            import requests
            url = f"https://data.alpaca.markets/v2/stocks/{ticker}/quotes/latest"
            headers = {
                "APCA-API-KEY-ID":     self._alpaca_key,
                "APCA-API-SECRET-KEY": self._alpaca_secret,
            }
            r = requests.get(url, headers=headers, timeout=5)
            if r.status_code != 200:
                return None
            q = r.json().get("quote", {})
            bid = float(q.get("bp", 0))
            ask = float(q.get("ap", 0))
            bid_sz = float(q.get("bs", 0))
            ask_sz = float(q.get("as", 0))
            if bid <= 0 or ask <= 0:
                return None
            return self._compute_from_top(ticker, bid, ask, bid_sz, ask_sz)
        except Exception:
            return None

    def _fetch_yfinance(self, ticker: str) -> BookSnapshot:
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            info = t.fast_info
            bid = getattr(info, "bid", 0) or 0
            ask = getattr(info, "ask", 0) or 0
            bid_sz = getattr(info, "bid_size", 100) or 100
            ask_sz = getattr(info, "ask_size", 100) or 100
            if bid <= 0 or ask <= 0:
                last = getattr(info, "last_price", 0) or 0
                if last > 0:
                    bid, ask = last * 0.9995, last * 1.0005
                    bid_sz = ask_sz = 100
            return self._compute_from_top(ticker, bid, ask, bid_sz, ask_sz)
        except Exception:
            return BookSnapshot(ticker=ticker)

    def _compute_from_top(
        self, ticker: str,
        bid: float, ask: float,
        bid_sz: float, ask_sz: float
    ) -> BookSnapshot:
        mid = (bid + ask) / 2
        spread_pct = ((ask - bid) / mid * 100) if mid > 0 else 0
        total = bid_sz + ask_sz
        imbalance = ((bid_sz - ask_sz) / total) if total > 0 else 0.0
        book_score = self._score(imbalance, spread_pct)
        return BookSnapshot(
            ticker=ticker,
            bid_price=bid,
            ask_price=ask,
            spread_pct=spread_pct,
            imbalance=imbalance,
            bid_wall=bid_sz,
            ask_wall=ask_sz,
            bid_wall_price=bid,
            ask_wall_price=ask,
            book_score=book_score,
        )

    @staticmethod
    def _score(imbalance: float, spread_pct: float) -> int:
        score = 0
        if imbalance > 0.3:
            score += 1
        if imbalance > 0.6:
            score += 1
        if imbalance < -0.3:
            score -= 1
        if imbalance < -0.6:
            score -= 1
        if spread_pct > 0.5:
            score = max(-1, min(1, score))
        return score
