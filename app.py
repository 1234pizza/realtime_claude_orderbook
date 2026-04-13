import streamlit as st
import time
from datetime import datetime
from data_source_realtime import DataSource

st.set_page_config(page_title="Market Terminal", layout="wide", page_icon="📊")


# ─────────────────────────────────────────────
# AI Analysis via Anthropic API
# ─────────────────────────────────────────────
def build_prompt(oversold_rows: list, overbought_rows: list) -> str:
    def fmt(rows):
        lines = []
        for r in rows:
            lines.append(
                f"  {r['Ticker']} ({r['Index']}): Price={r['Price']}, RSI={r['14d RSI']}, "
                f"StochRSI={r['StochRSI']}, BB%B={r['BB %B']}, Williams%R={r['Williams %R']}, "
                f"MACD Hist={r['MACD Hist']}, ADX={r['ADX']}, VWAP Dist%={r['VWAP Dist %']}, "
                f"Vol Ratio={r['Vol Ratio']}, Today%={r['Today %']}, "
                f"Book Imbal={r.get('Book Imbal', 'n/a')}, Book Score={r.get('Book Score', 'n/a')}, "
                f"Bull Score={r.get('Bull Score', '')}, Bear Score={r.get('Bear Score', '')}"
            )
        return "\n".join(lines) if lines else "  None"

    return f"""You are a concise technical analysis assistant for a day trader.

Below are the top oversold and overbought stocks from a live market dashboard, ranked by signal strength.

OVERSOLD STOCKS (potential bounce candidates):
{fmt(oversold_rows)}

OVERBOUGHT STOCKS (potential pullback candidates):
{fmt(overbought_rows)}

For each stock, write ONE short paragraph (2-3 sentences max) explaining:
- Which specific indicators are triggering and what they suggest
- Whether the orderbook (Book Imbal, Book Score) confirms or contradicts the signal
- Whether the signal looks convincing or mixed (e.g. ADX high = trending, makes reversal less reliable)
- One key risk or caveat

Format your response exactly like this for each stock:

\u2705 TICKER (INDEX) \u2014 Oversold
<your analysis>

\ud83d\udd34 TICKER (INDEX) \u2014 Overbought
<your analysis>

Be direct and specific. No disclaimers. No generic filler. Traders only need the key facts."""


@st.cache_data(ttl=120)
def get_ai_analysis(oversold_json: str, overbought_json: str) -> str:
    import json
    import requests
    oversold_rows   = json.loads(oversold_json)
    overbought_rows = json.loads(overbought_json)
    prompt = build_prompt(oversold_rows, overbought_rows)
    try:
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"Content-Type": "application/json"},
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 1500,
                "messages": [{"role": "user", "content": prompt}]
            },
            timeout=30
        )
        data = response.json()
        return data["content"][0]["text"]
    except Exception as e:
        return f"AI analysis unavailable: {e}"


# ─────────────────────────────────────────────
# Cached resource
# ─────────────────────────────────────────────
@st.cache_resource
def get_data_source():
    return DataSource()


# ─────────────────────────────────────────────
# Stylers
# ─────────────────────────────────────────────
def style_full(styler):
    styler.map(lambda v: 'background-color: #1E90FF; color:white; font-weight:bold;' if v <= 35
               else ('background-color: #FF4500; color:white; font-weight:bold;' if v >= 65 else ''),
               subset=['14d RSI'])
    styler.map(lambda v: 'background-color: #1E90FF; color:white;' if v <= 0.2
               else ('background-color: #FF4500; color:white;' if v >= 0.8 else ''),
               subset=['StochRSI'])
    styler.map(lambda v: 'background-color: #1565C0; color:white;' if v < 0.0
               else ('background-color: #BF360C; color:white;' if v > 1.0 else ''),
               subset=['BB %B'])
    styler.map(lambda v: 'background-color: #0D47A1; color:white;' if v < -80
               else ('background-color: #E64A19; color:white;' if v > -20 else ''),
               subset=['Williams %R'])
    styler.map(lambda v: 'background-color: #2E7D32; color:white;' if v > 0
               else ('background-color: #7B1FA2; color:white;' if v < 0 else ''),
               subset=['MACD Hist'])
    styler.map(lambda v: 'background-color: #F9A825; color:black; font-weight:bold;' if v >= 25 else '',
               subset=['ADX'])
    styler.map(lambda v: 'background-color: #1B5E20; color:white;' if v < -1.5
               else ('background-color: #B71C1C; color:white;' if v > 1.5 else ''),
               subset=['VWAP Dist %'])
    styler.map(lambda v: 'background-color: #FF8F00; color:black; font-weight:bold;' if v >= 2.0 else '',
               subset=['Vol Ratio'])
    styler.map(lambda v: 'background-color: #00695C; color:white; font-weight:bold;' if v >= 3
               else ('background-color: #1B5E20; color:white;' if v == 2 else ''),
               subset=['Bull Score'])
    styler.map(lambda v: 'background-color: #6A1B9A; color:white; font-weight:bold;' if v >= 3
               else ('background-color: #880E4F; color:white;' if v == 2 else ''),
               subset=['Bear Score'])
    styler.map(lambda v: 'border: 2px solid #FFD700;' if abs(v) >= 1.0 else '',
               subset=['1h Change %'])
    if 'Book Imbal' in styler.columns:
        styler.map(lambda v: 'background-color: #1E90FF; color:white; font-weight:bold;' if v > 0.4
                   else ('background-color: #FF4500; color:white; font-weight:bold;' if v < -0.4 else ''),
                   subset=['Book Imbal'])
    return styler


def style_momentum(styler):
    styler.map(lambda v: 'background-color: #2E7D32; color:white;' if v > 0
               else ('background-color: #7B1FA2; color:white;' if v < 0 else ''),
               subset=['MACD Hist'])
    styler.map(lambda v: 'background-color: #F9A825; color:black; font-weight:bold;' if v >= 25 else '',
               subset=['ADX'])
    styler.map(lambda v: 'border: 2px solid #FFD700;' if abs(v) >= 1.0 else '',
               subset=['1h Change %'])
    return styler


def style_volume(styler):
    styler.map(lambda v: 'background-color: #FF8F00; color:black; font-weight:bold;' if v >= 2.0
               else ('background-color: #FFB300; color:black;' if v >= 1.5 else ''),
               subset=['Vol Ratio'])
    styler.map(lambda v: 'background-color: #1B5E20; color:white;' if v < -1.5
               else ('background-color: #B71C1C; color:white;' if v > 1.5 else ''),
               subset=['VWAP Dist %'])
    return styler


def style_orderbook(styler):
    if 'Book Imbal' in styler.columns:
        styler.map(lambda v: 'background-color: #1E90FF; color:white; font-weight:bold;' if v > 0.4
                   else ('background-color: #FF4500; color:white; font-weight:bold;' if v < -0.4 else ''),
                   subset=['Book Imbal'])
    if 'Spread%' in styler.columns:
        styler.map(lambda v: 'background-color: #B71C1C; color:white;' if v > 0.5
                   else ('background-color: #1B5E20; color:white;' if v < 0.1 else ''),
                   subset=['Spread%'])
    if 'Book Score' in styler.columns:
        styler.map(lambda v: 'background-color: #00695C; color:white; font-weight:bold;' if v >= 2
                   else ('background-color: #6A1B9A; color:white; font-weight:bold;' if v <= -2 else ''),
                   subset=['Book Score'])
    return styler


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    st.title("📊 Market Terminal — Momentum & Signal Center")

    # ── Sidebar ──────────────────────────────
    st.sidebar.header("Controls")

    if st.sidebar.button("🔄 Force Refresh Now"):
        st.cache_data.clear()
        st.rerun()

    index_filter = st.sidebar.multiselect(
        "Filter by Index", options=["SMI", "DAX", "NASDAQ", "SP500"],
        default=["SMI", "DAX", "NASDAQ", "SP500"]
    )
    score_threshold = st.sidebar.slider(
        "Min Bull/Bear Score", min_value=1, max_value=7, value=3
    )
    adx_filter = st.sidebar.checkbox(
        "Only O/S & O/B when ADX < 25 (ranging markets)", value=False
    )
    book_filter = st.sidebar.checkbox(
        "Only show orderbook signals with tight spread (< 0.5%)", value=False
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Last Sync:** {datetime.now().strftime('%H:%M:%S')}")
    st.sidebar.info("Auto-refreshes every 60 seconds.")

    # ── Fetch ─────────────────────────────────
    ds = get_data_source()
    with st.spinner("Fetching market data & calculating indicators…"):
        try:
            df = ds.get_market_data()
        except Exception as e:
            st.error(f"Data fetch failed: {e}")
            st.stop()

    if df.empty:
        st.warning("No data returned. If the market is open, try Force Refresh.")
        st.stop()

    if index_filter:
        df = df[df['Index'].isin(index_filter)]

    df_sig = df[df['ADX'] < 25].copy() if adx_filter else df.copy()

    # ── ROW 1: High-Conviction Composite Scores ──
    with st.container(border=True):
        st.subheader(f"🏆 High-Conviction Signals  (Bull/Bear Score ≥ {score_threshold})")
        cb, cbr = st.columns(2)

        top_bull = df_sig[df_sig['Bull Score'] >= score_threshold].sort_values('Bull Score', ascending=False)
        top_bear = df_sig[df_sig['Bear Score'] >= score_threshold].sort_values('Bear Score', ascending=False)

        with cb:
            st.markdown("### 🟢 Top Bullish Setups")
            if top_bull.empty:
                st.info("No tickers meet this threshold.")
            else:
                bull_cols = ['Index', 'Ticker', 'Bull Score', 'Price', '14d RSI',
                             'StochRSI', 'BB %B', 'VWAP Dist %', 'Vol Ratio']
                if 'Book Imbal' in top_bull.columns:
                    bull_cols.append('Book Imbal')
                st.dataframe(top_bull[bull_cols], hide_index=True, use_container_width=True)

        with cbr:
            st.markdown("### 🔴 Top Bearish Setups")
            if top_bear.empty:
                st.info("No tickers meet this threshold.")
            else:
                bear_cols = ['Index', 'Ticker', 'Bear Score', 'Price', '14d RSI',
                             'StochRSI', 'BB %B', 'VWAP Dist %', 'Vol Ratio']
                if 'Book Imbal' in top_bear.columns:
                    bear_cols.append('Book Imbal')
                st.dataframe(top_bear[bear_cols], hide_index=True, use_container_width=True)

    # ── AI PANEL ─────────────────────────────
    st.write("")
    with st.container(border=True):
        st.subheader("🤖 AI Signal Breakdown  (Top Oversold & Overbought)")
        st.caption("Auto-generated from live indicator data. Refreshes every 2 minutes.")

        ai_oversold = df_sig[
            (df_sig['14d RSI'] <= 30) &
            (df_sig['StochRSI'] <= 0.15) &
            (df_sig['Bull Score'] >= 3)
        ].sort_values('Bull Score', ascending=False).head(4)

        ai_overbought = df_sig[
            (df_sig['14d RSI'] >= 70) &
            (df_sig['StochRSI'] >= 0.85) &
            (df_sig['Bear Score'] >= 3)
        ].sort_values('Bear Score', ascending=False).head(4)

        ai_cols = ['Index', 'Ticker', 'Price', '14d RSI', 'StochRSI', 'BB %B',
                   'Williams %R', 'MACD Hist', 'ADX', 'VWAP Dist %', 'Vol Ratio',
                   'Today %', 'Bull Score', 'Bear Score']
        for c in ['Book Imbal', 'Book Score']:
            if c in df_sig.columns:
                ai_cols.append(c)

        if ai_oversold.empty and ai_overbought.empty:
            st.info("No strong oversold/overbought signals detected right now.")
        else:
            import json
            available_cols = [c for c in ai_cols if c in ai_oversold.columns]
            oversold_json   = ai_oversold[available_cols].to_dict('records')
            overbought_json = ai_overbought[available_cols].to_dict('records')

            with st.spinner("Generating AI analysis…"):
                analysis = get_ai_analysis(
                    json.dumps(oversold_json),
                    json.dumps(overbought_json)
                )

            left, right = st.columns(2)
            lines = analysis.strip().split("\n\n")
            oversold_blocks  = [b for b in lines if "Oversold"  in b]
            overbought_blocks = [b for b in lines if "Overbought" in b]

            with left:
                st.markdown("#### 🟢 Oversold — Bounce Candidates")
                for block in oversold_blocks:
                    ticker_line, *body = block.strip().split("\n")
                    st.markdown(f"**{ticker_line.strip()}**")
                    st.markdown(" ".join(body).strip())
                    st.divider()

            with right:
                st.markdown("#### 🔴 Overbought — Pullback Candidates")
                for block in overbought_blocks:
                    ticker_line, *body = block.strip().split("\n")
                    st.markdown(f"**{ticker_line.strip()}**")
                    st.markdown(" ".join(body).strip())
                    st.divider()

    # ── ROW 2: O/S · O/B Stack ────────────────
    st.write("")
    with st.container(border=True):
        st.subheader("📉 Oversold / Overbought Stack  (RSI · StochRSI · BB%B · Williams%R)")
        c1, c2 = st.columns(2)

        oversold = df_sig[
            (df_sig['14d RSI'] <= 35) |
            (df_sig['StochRSI'] <= 0.2) |
            (df_sig['BB %B'] <= 0.0)
        ].sort_values('14d RSI')

        overbought = df_sig[
            (df_sig['14d RSI'] >= 65) |
            (df_sig['StochRSI'] >= 0.8) |
            (df_sig['BB %B'] >= 1.0)
        ].sort_values('14d RSI', ascending=False)

        with c1:
            st.markdown("**🔵 Oversold**")
            st.dataframe(
                oversold[['Index', 'Ticker', '14d RSI', 'StochRSI', 'BB %B', 'Williams %R', 'Price', 'Today %']],
                hide_index=True, use_container_width=True
            )
        with c2:
            st.markdown("**🟠 Overbought**")
            st.dataframe(
                overbought[['Index', 'Ticker', '14d RSI', 'StochRSI', 'BB %B', 'Williams %R', 'Price', 'Today %']],
                hide_index=True, use_container_width=True
            )

    # ── ROW 3: Orderbook Pressure ─────────────
    st.write("")
    with st.container(border=True):
        st.subheader("📖 Orderbook Pressure  (Bid/Ask Imbalance · Walls · Spread)")
        st.caption(
            "Book Imbal > +0.4 = bid-heavy (buyers dominating). "
            "< -0.4 = ask-heavy (sellers dominating). "
            "Tight spread (green) = reliable signal. Wide spread (red) = illiquid, treat with caution."
        )

        if 'Book Imbal' not in df.columns:
            st.info("Orderbook data unavailable — check ALPACA_KEY / ALPACA_SECRET env vars or network.")
        else:
            ob_source = df_sig.copy()
            if book_filter and 'Spread%' in ob_source.columns:
                ob_source = ob_source[ob_source['Spread%'] < 0.5]

            ob_df = ob_source[ob_source['Book Score'].abs() >= 1].sort_values(
                'Book Imbal', ascending=False
            )

            if ob_df.empty:
                st.info("No strong orderbook pressure signals right now.")
            else:
                ob_cols = ['Index', 'Ticker', 'Price', 'Book Imbal',
                           'Bid Wall', 'Ask Wall', 'Spread%',
                           'Book Score', 'Bull Score', 'Bear Score']
                available = [c for c in ob_cols if c in ob_df.columns]
                st.dataframe(
                    style_orderbook(ob_df[available].style).format(precision=3),
                    hide_index=True,
                    use_container_width=True,
                )

            # Bid/Ask depth bar for top pressure ticker
            has_walls = 'Bid Wall' in df.columns and 'Ask Wall' in df.columns
            if not ob_df.empty and has_walls:
                top = ob_df.iloc[0]
                bid_val = float(top.get("Bid Wall", 0) or 0)
                ask_val = float(top.get("Ask Wall", 0) or 0)
                total_val = bid_val + ask_val or 1
                bid_pct = bid_val / total_val
                ask_pct = ask_val / total_val
                imbal_val = float(top.get("Book Imbal", 0) or 0)
                imbal_dir = "Bid-heavy 🟢" if imbal_val > 0 else "Ask-heavy 🔴"

                st.markdown(
                    f"**Top pressure signal: {top['Ticker']}** — "
                    f"Imbalance: `{imbal_val:+.3f}` ({imbal_dir})"
                )
                st.markdown(
                    f"""
                    <div style='display:flex;height:22px;border-radius:4px;overflow:hidden;
                                margin:4px 0 12px;font-size:11px;font-weight:600'>
                      <div style='width:{bid_pct*100:.1f}%;background:#1E90FF;
                                  display:flex;align-items:center;justify-content:center;color:white'>
                        Bid {bid_pct*100:.0f}%
                      </div>
                      <div style='width:{ask_pct*100:.1f}%;background:#FF4500;
                                  display:flex;align-items:center;justify-content:center;color:white'>
                        Ask {ask_pct*100:.0f}%
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Book imbalance leaderboard
            st.markdown("##### Book Imbalance Leaderboard")
            lb_col1, lb_col2 = st.columns(2)
            if 'Book Imbal' in df_sig.columns:
                lb_cols = ['Ticker', 'Index', 'Price', 'Book Imbal', 'Spread%']
                with lb_col1:
                    st.markdown("**🟢 Strongest Bid Pressure**")
                    top_bid = df_sig[df_sig['Book Imbal'] > 0].nlargest(5, 'Book Imbal')
                    if top_bid.empty:
                        st.info("None detected.")
                    else:
                        lb_avail = [c for c in lb_cols if c in top_bid.columns]
                        st.dataframe(top_bid[lb_avail], hide_index=True, use_container_width=True)
                with lb_col2:
                    st.markdown("**🔴 Strongest Ask Pressure**")
                    top_ask = df_sig[df_sig['Book Imbal'] < 0].nsmallest(5, 'Book Imbal')
                    if top_ask.empty:
                        st.info("None detected.")
                    else:
                        lb_avail = [c for c in lb_cols if c in top_ask.columns]
                        st.dataframe(top_ask[lb_avail], hide_index=True, use_container_width=True)

    # ── ROW 4: Momentum Panel ─────────────────
    st.write("")
    with st.container(border=True):
        st.subheader("📊 Momentum Panel  (MACD · ADX · OBV Trend)")
        st.caption("ADX ≥ 25 = trending (yellow). MACD Hist: green = bullish, purple = bearish.")
        mom_df = df[['Index', 'Ticker', 'Price', 'MACD Hist', 'ADX', 'OBV Trend', '1h Change %', 'Today %']] \
                   .sort_values('MACD Hist', ascending=False)
        st.dataframe(style_momentum(mom_df.style).format(precision=3),
                     hide_index=True, use_container_width=True, height=350)

    # ── ROW 5: Volume Intelligence ────────────
    st.write("")
    with st.container(border=True):
        st.subheader("📦 Volume Intelligence  (Vol Ratio · VWAP Dist %)")
        st.caption("Vol Ratio > 2× average = institutional activity (orange). VWAP distance = intraday positioning.")
        vol_df = df[df['Vol Ratio'] >= 1.5].sort_values('Vol Ratio', ascending=False)
        vol_cols = ['Index', 'Ticker', 'Price', 'Vol Ratio', 'Volume', 'VWAP Dist %', 'Bull Score', 'Bear Score']
        if 'Book Imbal' in vol_df.columns:
            vol_cols.append('Book Imbal')
        st.dataframe(
            style_volume(vol_df[vol_cols].style).format(precision=2),
            hide_index=True, use_container_width=True
        )

    # ── ROW 6: Hourly Trend ───────────────────
    st.write("")
    with st.container(border=True):
        st.subheader("⏳ Hourly Trend Watch  (±1.0% Impulse)")
        hourly = df[df['1h Change %'].abs() >= 1.0].sort_values('1h Change %', ascending=False)
        hourly_cols = ['Index', 'Ticker', 'Price', '1h Change %', 'Volume', '14d RSI', 'Bull Score', 'Bear Score']
        if 'Book Imbal' in hourly.columns:
            hourly_cols.append('Book Imbal')
        st.dataframe(hourly[hourly_cols], hide_index=True, use_container_width=True)

    # ── FULL TABLE ────────────────────────────
    st.divider()
    st.subheader("📋 Full Market Overview")
    st.caption("Sorted by 1h Change. Blue = oversold · Red/orange = overbought · Yellow = trending (ADX) · Orange = high volume.")

    display_cols = [
        'Index', 'Ticker', 'Price', 'Today %', '1h Change %',
        '14d RSI', 'StochRSI', 'BB %B', 'Williams %R',
        'MACD Hist', 'ADX', 'Vol Ratio', 'VWAP Dist %',
        'Bull Score', 'Bear Score', 'Last Sync'
    ]
    if 'Book Imbal' in df.columns:
        display_cols.insert(display_cols.index('Bull Score'), 'Book Imbal')

    available_display = [c for c in display_cols if c in df.columns]
    styled_full = style_full(
        df[available_display].sort_values('1h Change %', ascending=False).style
    ).format(precision=2)
    st.dataframe(styled_full, use_container_width=True, height=500, hide_index=True)

    # ── Legend ────────────────────────────────
    with st.expander("📖 Indicator Legend"):
        st.markdown("""
| Indicator | What it measures | Signal thresholds |
|---|---|---|
| **14d RSI** | Momentum on *closed* daily candles (today excluded) | < 35 oversold · > 65 overbought |
| **StochRSI** | RSI of RSI — catches reversals earlier | < 0.2 oversold · > 0.8 overbought |
| **BB %B** | Price position within Bollinger Bands | < 0 below lower band · > 1 above upper band |
| **Williams %R** | Range-based oscillator (high/low) | < −80 oversold · > −20 overbought |
| **MACD Hist** | Momentum acceleration 12/26/9 | Positive = bullish · Negative = bearish |
| **ADX** | Trend strength filter | ≥ 25 = trending (O/S + O/B less reliable in trending markets) |
| **OBV Trend** | Volume-pressure slope | Positive = accumulation · Negative = distribution |
| **Vol Ratio** | Current vs 20-day avg volume | ≥ 2× = likely institutional activity |
| **VWAP Dist %** | Distance from intraday VWAP | Negative = below VWAP (intraday oversold) |
| **Book Imbal** | Bid qty vs ask qty at top book levels | > +0.4 bid-heavy · < -0.4 ask-heavy |
| **Spread%** | Bid-ask spread as % of mid price | < 0.1% = tight/reliable · > 0.5% = wide/illiquid |
| **Book Score** | Orderbook pressure contribution to Bull/Bear | Feeds directly into composite scores |
| **Bull/Bear Score** | Count of indicators agreeing (0–9 with book) | ≥ 3 = high-conviction setup |
        """)

    # ── Auto-refresh ──────────────────────────
    time.sleep(60)
    st.rerun()


if __name__ == "__main__":
    main()
