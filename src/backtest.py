import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


def _clean(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]                      # drop junk header rows
    df = df.apply(pd.to_numeric, errors="coerce")  # force numbers
    df = df.dropna(subset=["Close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def load_data(ticker="RELIANCE.NS", period="2y"):
    os.makedirs("data", exist_ok=True)
    path = f"data/{ticker}.csv"
    if os.path.exists(path):
        return _clean(pd.read_csv(path, index_col=0))
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    df = _clean(df)
    df.to_csv(path)
    return df

def ma_crossover(df, fast=20, slow=50):
    """1 = hold the stock, 0 = stay in cash."""
    fast_ma = df["Close"].rolling(fast).mean()
    slow_ma = df["Close"].rolling(slow).mean()
    return (fast_ma > slow_ma).astype(int)


def backtest(df, signal, cost=0.001):
    out = pd.DataFrame(index=df.index)
    out["ret"] = df["Close"].pct_change()
    out["position"] = signal.shift(1).fillna(0)       # trade on the NEXT day
    out["trade"] = out["position"].diff().abs().fillna(0)
    out["strategy"] = out["position"] * out["ret"] - cost * out["trade"]
    out = out.dropna(subset=["ret"])
    out["equity"] = (1 + out["strategy"]).cumprod()
    out["buyhold"] = (1 + out["ret"]).cumprod()
    return out


def metrics(out):
    r = out["strategy"]
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0
    drawdown = (out["equity"] / out["equity"].cummax() - 1).min()
    return {
        "Strategy return %": round((out["equity"].iloc[-1] - 1) * 100, 2),
        "Buy & hold return %": round((out["buyhold"].iloc[-1] - 1) * 100, 2),
        "Sharpe ratio": round(sharpe, 2),
        "Max drawdown %": round(drawdown * 100, 2),
        "Number of trades": int(out["trade"].sum()),
    }


def plot(out, title):
    plt.figure(figsize=(10, 5))
    plt.plot(out["equity"], label="Strategy")
    plt.plot(out["buyhold"], label="Buy & hold")
    plt.title(title)
    plt.ylabel("Growth of 1 rupee")
    plt.legend()
    plt.tight_layout()
    plt.savefig("data/backtest.png")
    plt.show()


if __name__ == "__main__":
    df = load_data("RELIANCE.NS")
    signal = ma_crossover(df)
    for cost in (0.0, 0.001, 0.005):
        out = backtest(df, signal, cost)
        print(f"\nCost per trade: {cost * 100}%")
        for k, v in metrics(out).items():
            print(f"  {k}: {v}")
    plot(backtest(df, signal, 0.001), "MA crossover vs buy & hold (0.1% cost)")