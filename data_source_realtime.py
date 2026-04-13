import yfinance as yf
import pandas as pd
import streamlit as st
import numpy as np
import os
import logging
from datetime import datetime
from orderbook_fetcher import OrderbookFetcher


class DataSource:
    def __init__(self):
        raw_indices = {
            "SMI": ["NESN.SW", "NOVN.SW", "ROG.SW", "UBSG.SW", "ZURN.SW", "ABBN.SW", "CFR.SW", "ALC.SW",
                    "SREN.SW", "SIKA.SW", "LONN.SW", "GIVN.SW", "HOLN.SW", "GEBN.SW", "SCMN.SW",
                    "SLHN.SW", "LOGN.SW", "PGHN.SW", "BAER.SW", "SANDO.SW"],
            "DAX": ["SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "AIR.DE", "MBG.DE", "BMW.DE", "BAS.DE",
                    "BAYN.DE", "ADS.DE", "IFX.DE", "MUV2.DE", "DHL.DE", "RWE.DE", "DBK.DE",
                    "ENR.DE", "RHM.DE", "HEI.DE", "CON.DE", "BEI.DE"],
            "NASDAQ": ["AAPL", "MSFT", "AMZN", "NVDA", "AVGO", "META", "TSLA", "GOOGL", "GOOG",
                       "COST", "NFLX", "ADBE", "AMD", "PEP", "TMUS", "TXN", "INTC", "AMGN", "ISRG"],
            "SP500": ["BRK-B", "V", "JPM", "UNH", "JNJ", "XOM", "WMT", "MA", "LLY", "PG",
                      "HD", "CVX", "ABBV", "MRK", "KO", "ORCL", "BAC", "SCHW", "TMO", "AVB"]
        }

        # Deduplicate while preserving order
        self.index_config = {}
        seen = set()
        for idx, tickers in raw_indices.items():
            unique = []
            for t in tickers:
                if t not in seen:
                    unique.append(t)
                    seen.add(t)
            self.index_config[idx] = unique

        # Orderbook fetcher
        self._ob = OrderbookFetcher(
            alpaca_key=os.getenv("ALPACA_KEY", ""),
            alpaca_secret=os.getenv("ALPACA_SECRET", ""),
        )

    # ─────────────────────────────────────────
    # RSI helper (returns full series)
    # ─────────────────────────────────────────
    def _calc_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
        avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    # ─────────────────────────────────────────
    # RSI — closed candles only (today excluded)
    # ─────────────────────────────────────────
    def _rsi_closed(self, daily_close: pd.Series, period: int = 14) -> float:
        today = datetime.now().date()
        closed = daily_close[daily_close.index.date < today]
        if len(closed) < period + 1:
            return np.nan
        return round(float(self._calc_rsi(closed).iloc[-1]), 2)

    # ─────────────────────────────────────────
    # StochRSI
    # ─────────────────────────────────────────
    def _stoch_rsi(self, daily_close: pd.Series, rsi_period: int = 14, stoch_period: int = 14) -> float:
        today = datetime.now().date()
        closed = daily_close[daily_close.index.date < today]
        if len(closed) < rsi_period + stoch_period + 1:
            return np.nan
        rsi_series = self._calc_rsi(closed, rsi_period).dropna()
        if len(rsi_series) < stoch_period:
            return np.nan
        min_rsi = rsi_series.rolling(stoch_period).min()
        max_rsi = rsi_series.rolling(stoch_period).max()
        stoch = (rsi_series - min_rsi) / (max_rsi - min_rsi).replace(0, np.nan)
        return round(float(stoch.iloc[-1]), 3)

    # ─────────────────────────────────────────
    # Bollinger Band %B
    # ─────────────────────────────────────────
    def _bb_pct_b(self, daily_close: pd.Series, period: int = 20, std_dev: float = 2.0) -> float:
        if len(daily_close) < period:
            return np.nan
        mean  = daily_close.rolling(period).mean()
        std   = daily_close.rolling(period).std()
        upper = mean + std_dev * std
        lower = mean - std_dev * std
        pct_b = (daily_close - lower) / (upper - lower).replace(0, np.nan)
        return round(float(pct_b.iloc[-1]), 3)

    # ─────────────────────────────────────────
    # Williams %R
    # ─────────────────────────────────────────
    def _williams_r(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
        if len(close) < period:
            return np.nan
        hh = high.rolling(period).max()
        ll  = low.rolling(period).min()
        wr  = -100 * (hh - close) / (hh - ll).replace(0, np.nan)
        return round(float(wr.iloc[-1]), 2)

    # ─────────────────────────────────────────
    # MACD Histogram
    # ─────────────────────────────────────────
    def _macd_hist(self, daily_close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> float:
        if len(daily_close) < slow + signal:
            return np.nan
        ema_fast    = daily_close.ewm(span=fast,   adjust=False).mean()
        ema_slow    = daily_close.ewm(span=slow,   adjust=False).mean()
        macd_line   = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        return round(float((macd_line - signal_line).iloc[-1]), 4)

    # ─────────────────────────────────────────
    # ADX
    # ─────────────────────────────────────────
    def _adx(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
        if len(close) < period * 2:
            return np.nan
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low  - close.shift()).abs()
        ], axis=1).max(axis=1)
        up   = high.diff()
        down = -low.diff()
        plus_dm  = np.where((up > down)   & (up > 0),   up,   0.0)
        minus_dm = np.where((down > up)   & (down > 0), down, 0.0)
        atr      = tr.ewm(alpha=1/period, adjust=False).mean().replace(0, np.nan)
        plus_di  = 100 * pd.Series(plus_dm,  index=close.index).ewm(alpha=1/period, adjust=False).mean() / atr
        minus_di = 100 * pd.Series(minus_dm, index=close.index).ewm(alpha=1/period, adjust=False).mean() / atr
        dx  = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        adx = dx.ewm(alpha=1/period, adjust=False).mean()
        return round(float(adx.iloc[-1]), 2)

    # ─────────────────────────────────────────
    # Volume Ratio vs 20-day avg
    # ─────────────────────────────────────────
    def _vol_ratio(self, volume: pd.Series, period: int = 20) -> float:
        if len(volume) < period + 1:
            return np.nan
        avg = volume.iloc[:-1].rolling(period).mean().iloc[-1]
        return round(float(volume.iloc[-1] / avg), 2) if avg else np.nan

    # ─────────────────────────────────────────
    # OBV Trend slope (normalised)
    # ─────────────────────────────────────────
    def _obv_trend(self, close: pd.Series, volume: pd.Series, period: int = 10) -> float:
        if len(close) < period + 1:
            return np.nan
        direction = np.sign(close.diff()).fillna(0)
        obv = (direction * volume).cumsum()
        obv_slice = obv.iloc[-period:]
        slope = np.polyfit(np.arange(len(obv_slice)), obv_slice.values, 1)[0]
        avg_vol = volume.iloc[-period:].mean()
        return round(float(slope / avg_vol) if avg_vol else 0.0, 4)

    # ─────────────────────────────────────────
    # VWAP Distance % (today's 1m session only)
    # ─────────────────────────────────────────
    def _vwap_dist(self, df_1m: pd.DataFrame) -> float:
        if df_1m is None or df_1m.empty:
            return np.nan
        try:
            today   = datetime.now().date()
            session = df_1m[df_1m.index.date == today]
            if session.empty:
                return np.nan
            typical = (session['High'] + session['Low'] + session['Close']) / 3
            vwap    = (typical * session['Volume']).cumsum() / session['Volume'].cumsum()
            curr    = session['Close'].iloc[-1]
            return round(float((curr - vwap.iloc[-1]) / vwap.iloc[-1] * 100), 2)
        except Exception:
            return np.nan

    # ─────────────────────────────────────────
    # Composite Bull / Bear Score  (0–7 base, up to 9 with book)
    # ─────────────────────────────────────────
    def _score(self, row: dict) -> tuple:
        bull = bear = 0

        rsi = row.get('14d RSI')
        if pd.notna(rsi):
            if rsi < 35:    bull += 1
            elif rsi > 65:  bear += 1

        srsi = row.get('StochRSI')
        if pd.notna(srsi):
            if srsi < 0.2:   bull += 1
            elif srsi > 0.8: bear += 1

        bb = row.get('BB %B')
        if pd.notna(bb):
            if bb < 0.0:   bull += 1
            elif bb > 1.0: bear += 1

        wr = row.get('Williams %R')
        if pd.notna(wr):
            if wr < -80:   bull += 1
            elif wr > -20: bear += 1

        macd = row.get('MACD Hist')
        if pd.notna(macd):
            if macd > 0:  bull += 1
            elif macd < 0: bear += 1

        vwap = row.get('VWAP Dist %')
        if pd.notna(vwap):
            if vwap < -1.5:  bull += 1
            elif vwap > 1.5: bear += 1

        # Volume amplifier
        vr = row.get('Vol Ratio')
        if pd.notna(vr) and vr > 1.5:
            if bull > bear:   bull += 1
            elif bear > bull: bear += 1

        return bull, bear

    # ─────────────────────────────────────────
    # Volume formatter
    # ─────────────────────────────────────────
    @staticmethod
    def _fmt_vol(v) -> str:
        if v >= 1_000_000: return f"{v/1_000_000:.2f}M"
        if v >= 1_000:     return f"{v/1_000:.1f}K"
        return str(int(v))

    # ─────────────────────────────────────────
    # Main fetch  (cached 60 s)
    # ─────────────────────────────────────────
    @st.cache_data(ttl=60)
    def get_market_data(_self) -> pd.DataFrame:
        try:
            all_tickers   = [t for tickers in _self.index_config.values() for t in tickers]
            ticker_to_idx = {t: idx for idx, tickers in _self.index_config.items() for t in tickers}

            data_1m = yf.download(all_tickers, period="7d",  interval="1m",
                                  group_by='ticker', auto_adjust=True, progress=False)
            data_1d = yf.download(all_tickers, period="90d", interval="1d",
                                  group_by='ticker', auto_adjust=True, progress=False)

            results = []
            for ticker in all_tickers:
                try:
                    df_1m = data_1m[ticker].dropna(subset=['Close'])
                    df_1d = data_1d[ticker].dropna(subset=['Close'])
                    if df_1m.empty or df_1d.empty:
                        continue

                    curr_p = float(df_1m['Close'].iloc[-1])

                    # Basic price changes
                    lookback_1h = min(61, len(df_1m))
                    change_1h   = (curr_p - df_1m['Close'].iloc[-lookback_1h]) / df_1m['Close'].iloc[-lookback_1h] * 100
                    lookback_2m = min(3, len(df_1m))
                    velocity_2m = (curr_p - df_1m['Close'].iloc[-lookback_2m]) / df_1m['Close'].iloc[-lookback_2m] * 100
                    today_pct   = (curr_p - df_1d['Open'].iloc[-1]) / df_1d['Open'].iloc[-1] * 100

                    c1d = df_1d['Close']
                    h1d = df_1d['High']
                    l1d = df_1d['Low']
                    v1d = df_1d['Volume']

                    row = {
                        'Index':         ticker_to_idx[ticker],
                        'Ticker':        ticker.split('.')[0],
                        'Price':         round(curr_p, 2),
                        'Today %':       round(today_pct, 2),
                        '1h Change %':   round(change_1h, 2),
                        '2m Velocity %': round(velocity_2m, 3),
                        'Last Sync':     df_1m.index[-1].strftime('%H:%M:%S'),

                        # O/S · O/B stack
                        '14d RSI':       _self._rsi_closed(c1d),
                        'StochRSI':      _self._stoch_rsi(c1d),
                        'BB %B':         _self._bb_pct_b(c1d),
                        'Williams %R':   _self._williams_r(h1d, l1d, c1d),

                        # Momentum
                        'MACD Hist':     _self._macd_hist(c1d),
                        'ADX':           _self._adx(h1d, l1d, c1d),
                        'OBV Trend':     _self._obv_trend(c1d, v1d),

                        # Volume
                        'Vol Ratio':     _self._vol_ratio(v1d),
                        'Volume':        _self._fmt_vol(int(v1d.iloc[-1])),

                        # Intraday
                        'VWAP Dist %':   _self._vwap_dist(df_1m),
                    }

                    bull, bear = _self._score(row)
                    row['Bull Score'] = bull
                    row['Bear Score'] = bear

                    results.append(row)

                except Exception:
                    continue

            if not results:
                return pd.DataFrame()

            df = pd.DataFrame(results).sort_values('Bull Score', ascending=False).reset_index(drop=True)

            # ── Orderbook enrichment ──────────────────
            try:
                df = _self._ob.enrich_dataframe(df)
                # Boost Bull/Bear score with book pressure signal
                df["Bull Score"] = (df["Bull Score"] + df["Book Score"].clip(lower=0)).astype(int)
                df["Bear Score"] = (df["Bear Score"] + (-df["Book Score"]).clip(lower=0)).astype(int)
            except Exception as e:
                logging.warning(f"Orderbook enrichment skipped: {e}")
                for col in ["Book Imbal", "Bid Wall", "Ask Wall", "Spread%", "Book Score"]:
                    if col not in df.columns:
                        df[col] = 0.0

            return df

        except Exception as e:
            st.error(f"Data fetch error: {e}")
            return pd.DataFrame()
