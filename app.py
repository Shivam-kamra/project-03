import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.simulation import run_simulation
from src.backtest import load_data, ma_crossover, backtest, metrics
from src.ml_signal import make_features, walk_forward, FEATURES

st.set_page_config(page_title="Project 03 | Trading Lab", page_icon="📈", layout="wide")

# ---------- styling ----------
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1250px;}

.hero {
    background: linear-gradient(135deg, #0f2a4a 0%, #12344d 45%, #0b6b63 100%);
    padding: 2rem 2.2rem; border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.08); margin-bottom: 1.2rem;
}
.hero h1 {margin: 0; font-size: 2.3rem; color: #ffffff;}
.hero p {margin: .4rem 0 .9rem; color: #b9c9de; font-size: 1.02rem;}
.badge {
    display: inline-block; padding: .25rem .75rem; margin: 0 .4rem .3rem 0;
    border-radius: 999px; font-size: .8rem; font-weight: 600;
    background: rgba(0,212,170,.15); color: #3ee8c4;
    border: 1px solid rgba(0,212,170,.35);
}

div[data-testid="stMetric"] {
    background: #131c2e; border: 1px solid #22304a; border-radius: 14px;
    padding: 14px 16px; box-shadow: 0 4px 14px rgba(0,0,0,.25);
}
div[data-testid="stMetric"] label {color: #8fa3c0;}
button[data-baseweb="tab"] {font-size: 1.02rem; font-weight: 600;}

.note {
    background: rgba(0,212,170,.08); border-left: 4px solid #00d4aa;
    padding: .8rem 1rem; border-radius: 8px; color: #cfe3f5; margin: .8rem 0;
}
.warn {
    background: rgba(255,170,0,.08); border-left: 4px solid #ffaa00;
    padding: .8rem 1rem; border-radius: 8px; color: #f3dfb5; margin: .8rem 0;
}
.footer {text-align: center; color: #6f819e; font-size: .85rem; margin-top: 2.5rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>📈 Project 03: Trading Lab</h1>
  <p>A simulated exchange, an honest backtester and an AI signal, all in one place.</p>
  <span class="badge">Order Book</span><span class="badge">Backtesting</span>
  <span class="badge">XGBoost</span><span class="badge">Walk-forward testing</span>
  <span class="badge">Python</span>
</div>
""", unsafe_allow_html=True)

TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]
PALETTE = ["#00d4aa", "#4da3ff", "#ffb74d", "#ff6b81"]

# ---------- sidebar ----------
st.sidebar.header("⚙️ Settings")
ticker = st.sidebar.selectbox("Stock (NSE)", TICKERS)
cost_pct = st.sidebar.slider("Cost per trade (%)", 0.0, 1.0, 0.1, 0.05)
cost = cost_pct / 100
st.sidebar.markdown("---")
st.sidebar.caption("Educational project. Not investment advice.")


# ---------- helpers ----------
def style(fig, title=None, height=380):
    fig.update_layout(
        template="plotly_dark", height=height, title=title,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=55, b=10), hovermode="x unified",
        legend=dict(orientation="h", y=1.15, x=0),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)")
    return fig


def line_chart(series, title, fill_first=False, height=380):
    fig = go.Figure()
    for i, (name, s) in enumerate(series.items()):
        s = pd.Series(s)
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, name=name, mode="lines",
            line=dict(width=2.2, color=PALETTE[i % len(PALETTE)]),
            fill="tozeroy" if (fill_first and i == 0) else None,
            fillcolor="rgba(0,212,170,0.12)",
        ))
    return style(fig, title, height)


def show_metrics(m):
    cols = st.columns(len(m))
    for col, (k, v) in zip(cols, m.items()):
        if k == "Strategy return %" and "Buy & hold return %" in m:
            col.metric(k, f"{v}%", f"{round(v - m['Buy & hold return %'], 2)}% vs buy & hold")
        else:
            col.metric(k, v)


def note(text, kind="note"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


@st.cache_data
def get_data(t):
    return load_data(t, "5y")


@st.cache_data
def run_sim(steps, seed):
    book, mids, spreads = run_simulation(steps=steps, seed=seed)
    return len(book.trades), mids, spreads


@st.cache_data
def run_ml(t):
    df = get_data(t)
    data = make_features(df)
    proba, model = walk_forward(data)
    return data, proba, dict(zip(FEATURES, model.feature_importances_))


tab1, tab2, tab3 = st.tabs(["🏦 Market simulation", "📊 Backtest", "🤖 ML signal"])

# ---------- tab 1: simulation ----------
with tab1:
    c1, c2 = st.columns(2)
    steps = c1.slider("Number of orders", 500, 5000, 3000, 500)
    seed = c2.number_input("Random seed", 0, 9999, 42)
    n_trades, mids, spreads = run_sim(steps, int(seed))
    show_metrics({
        "Trades executed": n_trades,
        "Final mid-price": round(mids[-1], 2),
        "Average spread": round(sum(spreads) / len(spreads), 3),
    })
    left, right = st.columns(2)
    left.plotly_chart(line_chart({"Mid-price": mids}, "Mid-price"),
                      use_container_width=True)
    right.plotly_chart(line_chart({"Spread": spreads}, "Bid-ask spread", fill_first=True),
                       use_container_width=True)
    note("<b>How to read this:</b> every step, one virtual trader sends a random buy or sell order. "
     "The order book matches it against waiting orders using price-time priority: the best price "
     "goes first, and ties go to the earlier order. A trade happens when a buyer's price meets a "
     "seller's price. The <b>mid-price</b> is the average of the best bid and best ask, so it moves "
     "as trades happen. The <b>spread</b> is the gap between them. A small spread means a busy, "
     "liquid market. The price here is generated entirely by the matching engine.")

# ---------- tab 2: backtest ----------
with tab2:
    df = get_data(ticker)
    c1, c2 = st.columns(2)
    fast = c1.slider("Fast average (days)", 5, 50, 20)
    slow = c2.slider("Slow average (days)", 20, 200, 50)
    if fast >= slow:
        note("Fast average must be shorter than slow average.", "warn")
    else:
        out = backtest(df, ma_crossover(df, fast, slow), cost)
        show_metrics(metrics(out))
        st.plotly_chart(
            line_chart({"Strategy": out["equity"], "Buy & hold": out["buyhold"]},
                       f"{ticker}: growth of 1 rupee"),
            use_container_width=True)
        dd = out["equity"] / out["equity"].cummax() - 1
        fig = go.Figure(go.Scatter(
            x=dd.index, y=dd.values * 100, mode="lines", name="Drawdown %",
            line=dict(color="#ff6b81", width=1.8),
            fill="tozeroy", fillcolor="rgba(255,107,129,0.18)"))
        st.plotly_chart(style(fig, "Drawdown (% below previous peak)", 280),
                        use_container_width=True)
        note("<b>The strategy:</b> hold the stock when the fast moving average is above the slow one, "
     "and stay in cash otherwise. Signals are traded on the <b>next day</b>, which avoids "
     "look-ahead bias, and every trade pays the cost you set in the sidebar. "
     "<b>Sharpe ratio</b> shows return per unit of risk (above 1 is decent). "
     "<b>Max drawdown</b> is the worst fall from a previous peak. "
     "<b>Buy &amp; hold</b> is the benchmark, because a strategy is only useful if it beats "
     "simply holding the stock after costs.")
# ---------- tab 3: ML ----------
with tab3:
    note("<b>How the AI works:</b> an XGBoost model looks at recent returns, volatility, volume "
     "change and distance from the 20-day average, then predicts whether tomorrow's close will "
     "be higher. It uses <b>walk-forward testing</b>: it trains only on past data, predicts the "
     "next block of unseen days, then retrains and rolls forward, so it never sees the future. "
     "Its accuracy is compared with a model that always says 'up'. Daily price direction is "
     "close to random, so a small edge, or none, is a normal and honest result.")
    if st.checkbox("Run ML model (first run takes about 30 seconds)"):
        df = get_data(ticker)
        data, proba, importance = run_ml(ticker)
        threshold = st.slider("Confidence needed to hold the stock", 0.50, 0.60, 0.50, 0.01)

        idx = proba.dropna().index
        pred = (proba.loc[idx] > threshold).astype(int)
        actual = data.loc[idx, "target"]
        df_t = df.loc[idx]
        acc = round((pred == actual).mean() * 100, 2)
        base = round(actual.mean() * 100, 2)

        show_metrics({"Test days": len(idx), "Model accuracy %": acc,
                      "Always-up accuracy %": base})

        ml_out = backtest(df_t, pred, cost)
        ma_out = backtest(df_t, ma_crossover(df).loc[idx], cost)
        ml_m, ma_m = metrics(ml_out), metrics(ma_out)

        st.markdown("**ML strategy**")
        show_metrics(ml_m)
        st.markdown("**Moving-average strategy**")
        show_metrics(ma_m)

        if ml_m["Strategy return %"] > ml_m["Buy & hold return %"] and acc > base:
            note("The ML model beat buy & hold and the always-up baseline in this test period. "
                 "Check other stocks before trusting it.")
        else:
            note("Honest result: the ML model did not clearly beat buy & hold after costs. "
                 "Daily price direction is very close to random, so this is expected.", "warn")

        st.plotly_chart(
            line_chart({"ML (XGBoost)": ml_out["equity"], "MA crossover": ma_out["equity"],
                        "Buy & hold": ml_out["buyhold"]},
                       "Test period: growth of 1 rupee"),
            use_container_width=True)

        imp = pd.Series(importance).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h",
                               marker_color="#00d4aa"))
        st.plotly_chart(style(fig, "Which features the model used most", 320),
                        use_container_width=True)

st.markdown('<div class="footer">Project 03 · Built by Shivam Kamra · '
            'Python, Streamlit, XGBoost · Educational use only</div>',
            unsafe_allow_html=True)