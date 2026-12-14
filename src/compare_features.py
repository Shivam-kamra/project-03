import pandas as pd
from src.backtest import load_data, backtest, metrics
from src.ml_signal import make_features, walk_forward, FEATURES, ALL_FEATURES

TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]
rows = []

for t in TICKERS:
    df = load_data(t, "5y")
    data = make_features(df)
    for name, feats in [("Base", FEATURES), ("Base + RSI + MACD", ALL_FEATURES)]:
        proba, _ = walk_forward(data, feats)
        idx = proba.dropna().index
        for th in (0.50, 0.55):
            pred = (proba.loc[idx] > th).astype(int)
            m = metrics(backtest(df.loc[idx], pred))
            rows.append({
                "Stock": t,
                "Features": name,
                "Threshold": th,
                "Trades": m["Number of trades"],
                "Strategy %": m["Strategy return %"],
                "Buy&hold %": m["Buy & hold return %"],
                "Sharpe": m["Sharpe ratio"],
            })

print(pd.DataFrame(rows).to_string(index=False))