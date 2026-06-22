import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
STOCKS_FILE = ROOT / "stocks.csv"
PRICES_FILE = ROOT / "price_points.csv"

HORIZONS = {
    "1m": "بعد دقيقة",
    "5m": "بعد 5 دقائق",
    "15m": "بعد 15 دقيقة",
    "30m": "بعد 30 دقيقة",
    "60m": "بعد ساعة",
    "240m": "بعد 4 ساعات",
}

RISK_PROFILES = {
    "Conservative (0.5%)": 0.005,
    "Balanced (1.0%)": 0.01,
    "Aggressive (2.0%)": 0.02,
}

# -----------------------------
# Data
# -----------------------------
@st.cache_data
def load_data():
    stocks = pd.read_csv(STOCKS_FILE)
    prices = pd.read_csv(PRICES_FILE, parse_dates=["datetime"])
    # enforce dtypes
    for c in ["open","high","low","close","volume"]:
        prices[c] = pd.to_numeric(prices[c], errors="coerce")
    prices = prices.dropna(subset=["datetime","stock_id","close"])
    return stocks, prices

def df_for_stock(prices: pd.DataFrame, stock_id: str) -> pd.DataFrame:
    df = prices.loc[prices["stock_id"] == stock_id].sort_values("datetime").copy()
    if df.empty:
        return df
    # indicators
    df["ret_1"] = df["close"].pct_change()
    df["ma_10"] = df["close"].rolling(10).mean()
    df["ma_30"] = df["close"].rolling(30).mean()
    tr1 = (df["high"] - df["low"]).abs()
    tr2 = (df["high"] - df["close"].shift()).abs()
    tr3 = (df["low"] - df["close"].shift()).abs()
    df["atr_14"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1).rolling(14).mean()
    # RSI (14)
    delta = df["close"].diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean()
    rs = up / (down.replace(0, np.nan))
    df["rsi_14"] = 100 - (100 / (1 + rs))
    return df

# -----------------------------
# Demo "Model" (stable heuristic)
# -----------------------------
def horizon_scale(h: str) -> float:
    return {"1m": 0.3, "5m": 0.5, "15m": 0.8, "30m": 1.0, "60m": 1.3, "240m": 1.8}.get(h, 1.0)

def demo_predict(df: pd.DataFrame, horizon_key: str):
    """
    Returns:
      pred_price, expected_change_pct, prob_up
    """
    row = df.iloc[-1]
    close = float(row["close"])
    ma10 = float(row["ma_10"]) if pd.notna(row["ma_10"]) else close
    ma30 = float(row["ma_30"]) if pd.notna(row["ma_30"]) else close
    rsi = float(row["rsi_14"]) if pd.notna(row["rsi_14"]) else 50.0

    # momentum signal
    mom = (ma10 - ma30) / max(close, 1e-9)
    # rsi adjustment: avoid buying when overbought, boost when oversold
    rsi_adj = (50.0 - rsi) / 100.0  # positive when rsi>50? actually decreases signal
    signal = (mom * 1.5) + (-rsi_adj * 0.8)

    scale = horizon_scale(horizon_key)
    exp_change = float(np.clip(signal * 1.2 * scale, -0.03, 0.03))  # cap at +/-3% for clean demo
    pred = close * (1.0 + exp_change)

    # probability up: sigmoid on signal
    prob_up = 1.0 / (1.0 + np.exp(-signal * 8.0))
    return float(pred), float(exp_change * 100.0), float(prob_up)

# -----------------------------
# Risk Agent (rule-based)
# -----------------------------
def trade_plan(df: pd.DataFrame, horizon_key: str, capital: float, risk_pct: float):
    row = df.iloc[-1]
    close = float(row["close"])
    atr = float(row["atr_14"]) if pd.notna(row["atr_14"]) else close * 0.005

    pred, exp_change_pct, prob_up = demo_predict(df, horizon_key)

    # stop/take profit using ATR
    atr_mult = 1.8
    stop = close - atr_mult * atr
    stop = max(stop, close * 0.90)  # safety
    rr = 1.8
    tp = close + rr * (close - stop)

    # position sizing (risk per trade)
    risk_amount = capital * risk_pct
    per_share_risk = max(close - stop, close * 0.002)
    qty = int(max(risk_amount / per_share_risk, 0))
    est_cost = qty * close

    # cap cost to capital
    if est_cost > capital:
        qty = int(capital / close)
        est_cost = qty * close

    # expected P&L (very simplified)
    exp_gain = (tp - close) * qty
    exp_loss = (close - stop) * qty

    return {
        "pred_price": pred,
        "exp_change_pct": exp_change_pct,
        "prob_up": prob_up,
        "entry": close,
        "stop": float(stop),
        "take_profit": float(tp),
        "qty": int(qty),
        "est_cost": float(est_cost),
        "risk_amount": float(risk_amount),
        "exp_gain": float(exp_gain),
        "exp_loss": float(exp_loss),
        "rr": float((tp - close) / max(close - stop, 1e-9)),
    }

# -----------------------------
# Charts
# -----------------------------
def candlestick(df: pd.DataFrame, title: str):
    """Clear OHLC chart (demo-friendly, readable on projector)."""

    # Make sure types are numeric (some CSV/Excel exports may come as strings)
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Keep chart readable (avoid thousands of candles on projector)
    df = df.sort_values("datetime").tail(900).copy()

    fig = go.Figure()

    # Candles
    fig.add_trace(
        go.Candlestick(
            x=df["datetime"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="OHLC",
            increasing_line_width=2,
            decreasing_line_width=2,
            increasing_line_color="rgba(0, 200, 83, 1)",
            decreasing_line_color="rgba(255, 23, 68, 1)",
            increasing_fillcolor="rgba(0, 200, 83, 0.55)",
            decreasing_fillcolor="rgba(255, 23, 68, 0.55)",
        )
    )

    # Simple MAs (if available)
    if "ma_10" in df.columns:
        fig.add_trace(go.Scatter(x=df["datetime"], y=df["ma_10"], mode="lines", name="MA10", line=dict(width=2)))
    if "ma_30" in df.columns:
        fig.add_trace(go.Scatter(x=df["datetime"], y=df["ma_30"], mode="lines", name="MA30", line=dict(width=2, dash="dot")))

    # Volume (overlay, light)
    if "volume" in df.columns:
        fig.add_trace(
            go.Bar(
                x=df["datetime"],
                y=df["volume"],
                name="Volume",
                yaxis="y2",
                opacity=0.25,
            )
        )

    fig.update_layout(
        title=title,
        height=650,
        template="plotly_dark",
        margin=dict(l=10, r=10, t=60, b=10),
        font=dict(size=14),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        xaxis=dict(title="Time", showgrid=True, gridcolor="rgba(255,255,255,0.08)", rangeslider=dict(visible=False)),
        yaxis=dict(title="Price", showgrid=True, gridcolor="rgba(255,255,255,0.08)", fixedrange=False),
        yaxis2=dict(
            title="",
            overlaying="y",
            side="right",
            showgrid=False,
            rangemode="tozero",
            visible=False,
        ),
    )

    # Crosshair spikes (helps visibility)
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikedash="dot")
    fig.update_yaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikedash="dot")

    return fig

def equity_curve_chart(eq: pd.Series):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode="lines", name="Equity"))
    fig.update_layout(height=420, template="plotly_dark", margin=dict(l=10,r=10,t=40,b=10))
    return fig

# -----------------------------
# Backtest (clean demo)
# -----------------------------
def backtest_momentum(df: pd.DataFrame, horizon_key: str, capital: float, threshold: float, fee_bps: float):
    """
    Simple momentum strategy:
      - go long when prob_up >= threshold
      - exit when prob_up < 0.5
    Clean, deterministic, and fast.
    """
    df = df.dropna(subset=["ma_10","ma_30"]).copy()
    if len(df) < 80:
        return None, "بيانات غير كافية للباك تست"

    eq = capital
    position = 0
    entry = 0.0
    trades = []

    fee = fee_bps / 10000.0

    for i in range(60, len(df)):
        window = df.iloc[: i + 1]
        pred, exp_change_pct, prob_up = demo_predict(window, horizon_key)
        price = float(df.iloc[i]["close"])
        t = df.iloc[i]["datetime"]

        if position == 0 and prob_up >= threshold:
            # enter
            qty = int(eq / price)
            if qty <= 0:
                continue
            cost = qty * price
            cost *= (1 + fee)
            if cost > eq:
                qty = int(eq / (price * (1 + fee)))
                cost = qty * price * (1 + fee)
            if qty <= 0:
                continue
            eq -= cost
            position = qty
            entry = price
            trades.append({"time": t, "action": "BUY", "price": price, "qty": qty, "prob_up": prob_up})

        elif position > 0 and prob_up < 0.5:
            # exit
            proceeds = position * price * (1 - fee)
            pnl = (price - entry) * position - (entry * position * fee) - (price * position * fee)
            eq += proceeds
            trades.append({"time": t, "action": "SELL", "price": price, "qty": position, "pnl": pnl, "prob_up": prob_up})
            position = 0
            entry = 0.0

    # mark-to-market final
    if position > 0:
        price = float(df.iloc[-1]["close"])
        proceeds = position * price * (1 - fee)
        pnl = (price - entry) * position - (entry * position * fee) - (price * position * fee)
        eq += proceeds
        trades.append({"time": df.iloc[-1]["datetime"], "action": "SELL", "price": price, "qty": position, "pnl": pnl, "prob_up": 0.5})
        position = 0

    trades_df = pd.DataFrame(trades)
    # equity series (simple): use cumulative pnl on SELL rows
    eq_series = pd.Series([capital], index=[df.iloc[60]["datetime"]])
    cur = capital
    for _, r in trades_df.iterrows():
        if r["action"] == "SELL":
            cur += float(r.get("pnl", 0.0))
            eq_series.loc[pd.to_datetime(r["time"])] = cur
    eq_series = eq_series.sort_index().reindex(pd.to_datetime(df["datetime"].iloc[60:]), method="ffill").fillna(method="ffill")

    total_ret = (eq_series.iloc[-1] - capital) / capital * 100.0
    peak = eq_series.cummax()
    dd = (eq_series - peak) / peak * 100.0
    max_dd = float(dd.min())

    sells = trades_df[trades_df["action"] == "SELL"].copy()
    win_rate = float((sells["pnl"] > 0).mean() * 100.0) if not sells.empty else 0.0

    metrics = {
        "total_return_pct": float(total_ret),
        "max_drawdown_pct": float(max_dd),
        "trades": int(len(sells)),
        "win_rate_pct": float(win_rate),
        "final_equity": float(eq_series.iloc[-1]),
    }
    return (eq_series, trades_df, metrics), "✅ Backtest جاهز (Demo)"

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="StockVision (Demo Clean)", layout="wide")

# Global styles
st.markdown("""
<style>
    .block-container {padding-top: 1.2rem;}
    [data-testid="stSidebar"] {background: #0f172a;}
    [data-testid="stSidebar"] * {color: #e2e8f0;}
    .sv-card {background:#111827;border:1px solid #1f2937;border-radius:14px;padding:16px;}
</style>
""", unsafe_allow_html=True)

stocks, prices = load_data()

# Sidebar
st.sidebar.markdown("## 📌 StockVision")
page = st.sidebar.selectbox("Navigation", ["Dashboard", "Prediction", "Risk Management", "Best Stock", "Backtesting"])

stocks = stocks.copy()
stocks["label"] = stocks["symbol"].astype(str) + " — " + stocks["name"].astype(str)

selected_label = st.sidebar.selectbox("اختر السهم", stocks["label"].tolist(), index=0)
horizon_key = st.sidebar.selectbox("الأفق الزمني", list(HORIZONS.keys()), format_func=lambda k: HORIZONS[k], index=3)
capital = float(st.sidebar.number_input("رأس المال (SAR)", min_value=1000.0, value=10000.0, step=500.0))
risk_name = st.sidebar.selectbox("مستوى المخاطرة", list(RISK_PROFILES.keys()), index=1)
risk_pct = float(RISK_PROFILES[risk_name])

# resolve stock_id
stock_row = stocks.loc[stocks["label"] == selected_label].iloc[0]
stock_id = str(stock_row["id"])
symbol = str(stock_row["symbol"])
name = str(stock_row["name"])

df = df_for_stock(prices, stock_id)

# Header
c1, c2, c3, c4 = st.columns([2.1, 1, 1, 1])
c1.markdown(f"## 🏷️ {symbol} — {name}")
if not df.empty:
    last = df.iloc[-1]
    c2.metric("Last Close", f"{float(last['close']):.4f}")
    c3.metric("Last Time", str(pd.to_datetime(last["datetime"])).split(".")[0])
else:
    c2.metric("Last Close", "—")
    c3.metric("Last Time", "—")
c4.metric("Capital", f"{capital:,.0f} SAR")

# -----------------------------
# PAGES
# -----------------------------
if df.empty:
    st.error("لا توجد بيانات لهذا السهم في price_points.csv")
    st.stop()

if page == "Dashboard":
    st.subheader("📊 Price Overview")
    view = df.tail(250).copy()
    st.plotly_chart(candlestick(view, f"{symbol} — OHLC"), use_container_width=True)
    st.caption("Demo Clean: Dashboard لعرض الرسم بشكل احترافي.")
    st.stop()

if page == "Prediction":
    st.subheader("🔮 AI Prediction (Demo Clean)")
    if st.button("تشغيل التنبؤ"):
        pred, exp_change_pct, prob_up = demo_predict(df, horizon_key)
        colA, colB, colC = st.columns(3)
        colA.metric("Predicted Price", f"{pred:.4f}")
        colB.metric("Expected Change %", f"{exp_change_pct:+.2f}%")
        colC.metric("Prob Up", f"{prob_up*100:.1f}%")
        st.success("✅ تم توليد التنبؤ بنموذج Demo (بدون أخطاء وبشكل ثابت).")
    st.stop()

if page == "Risk Management":
    st.subheader("🛡️ Risk Management & Trade Plan (Agent)")
    if st.button("Generate Plan"):
        plan = trade_plan(df, horizon_key, capital, risk_pct)
        a,b,c,d = st.columns(4)
        a.metric("Entry", f"{plan['entry']:.4f}")
        b.metric("Stop Loss", f"{plan['stop']:.4f}")
        c.metric("Take Profit", f"{plan['take_profit']:.4f}")
        d.metric("RR", f"{plan['rr']:.2f}")
        e,f,g,h = st.columns(4)
        e.metric("Qty", f"{plan['qty']:,}")
        f.metric("Est. Cost", f"{plan['est_cost']:,.2f} SAR")
        g.metric("Risk/Trade", f"{plan['risk_amount']:,.2f} SAR")
        h.metric("Prob Up", f"{plan['prob_up']*100:.1f}%")
        st.info(f"**Expected P&L (Demo):** +{plan['exp_gain']:,.2f} SAR / -{plan['exp_loss']:,.2f} SAR")
    st.stop()

if page == "Best Stock":
    st.subheader("🏆 Best Stock (Auto Scan) — Demo Clean")
    scan_n = st.slider("كم سهم نفحص؟", min_value=5, max_value=50, value=10, step=5)
    min_prob = st.slider("Minimum Prob Up", min_value=0.50, max_value=0.80, value=0.55, step=0.01)

    if st.button("Scan Now"):
        # pick top by volume availability (simple)
        candidates = stocks.sample(min(scan_n, len(stocks)), random_state=7)
        rows = []
        for _, r in candidates.iterrows():
            sid = str(r["id"])
            dfi = df_for_stock(prices, sid)
            if dfi.empty or len(dfi) < 80:
                continue
            pred, exp_change_pct, prob_up = demo_predict(dfi, horizon_key)
            last_close = float(dfi.iloc[-1]["close"])
            atr = float(dfi.iloc[-1]["atr_14"]) if pd.notna(dfi.iloc[-1]["atr_14"]) else last_close*0.005
            vol = float(atr / max(last_close, 1e-9))
            score = (prob_up * (exp_change_pct/100.0 + 1e-6)) / max(vol, 1e-6)
            rows.append({
                "symbol": str(r["symbol"]),
                "name": str(r["name"]),
                "last_close": last_close,
                "pred_price": pred,
                "exp_change_%": exp_change_pct,
                "prob_up_%": prob_up*100.0,
                "score": score
            })
        out = pd.DataFrame(rows).sort_values("score", ascending=False)
        out = out[out["prob_up_%"] >= (min_prob*100.0)]
        if out.empty:
            st.warning("⚠️ ما لقينا نتائج تطابق الـ threshold (جرّب تقلله أو زود عدد الأسهم).")
        else:
            best = out.iloc[0]
            st.success(f"✅ أفضل سهم (Demo): **{best['symbol']} — {best['name']}** | ProbUp={best['prob_up_%']:.1f}% | ExpChange={best['exp_change_%']:+.2f}%")
            st.dataframe(out.head(20), use_container_width=True)
    st.stop()

if page == "Backtesting":
    st.subheader("🧪 Backtesting (Walk-forward Simulation) — Demo Clean")
    threshold = st.slider("Trade Threshold (Prob Up)", min_value=0.50, max_value=0.80, value=0.55, step=0.01)
    fee_bps = st.slider("Fee (bps)", min_value=0.0, max_value=20.0, value=5.0, step=1.0)

    if st.button("Run Backtest"):
        res, msg = backtest_momentum(df, horizon_key, capital, threshold, fee_bps)
        if res is None:
            st.error(msg)
        else:
            eq_series, trades_df, m = res
            st.success(msg)
            x1,x2,x3,x4 = st.columns(4)
            x1.metric("Total Return %", f"{m['total_return_pct']:+.2f}%")
            x2.metric("Max Drawdown %", f"{m['max_drawdown_pct']:.2f}%")
            x3.metric("Trades", f"{m['trades']}")
            x4.metric("Win Rate %", f"{m['win_rate_pct']:.1f}%")

            st.markdown("### 📈 Equity Curve")
            st.plotly_chart(equity_curve_chart(eq_series), use_container_width=True)

            st.markdown("### 🧾 Trades")
            show = trades_df.copy()
            if "pnl" in show.columns:
                show["pnl"] = pd.to_numeric(show["pnl"], errors="coerce")
            st.dataframe(show.tail(200), use_container_width=True)
    st.stop()
