import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from src.backtest import load_data, ma_crossover, backtest, metrics

FEATURES = ["ret_1", "ret_5", "ret_10", "vol_5", "vol_20", "vol_chg", "ma_ratio"]
ALL_FEATURES = FEATURES + ["rsi_14", "macd"]


def rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + gain / loss)


def make_features(df):
    close = df["Close"]
    ret = close.pct_change()
    f = pd.DataFrame(index=df.index)
    f["ret_1"] = ret
    f["ret_5"] = close.pct_change(5)
    f["ret_10"] = close.pct_change(10)
    f["vol_5"] = ret.rolling(5).std()
    f["vol_20"] = ret.rolling(20).std()
    f["vol_chg"] = df["Volume"].pct_change()
    f["ma_ratio"] = close / close.rolling(20).mean() - 1
    f["rsi_14"] = rsi(close)
    f["macd"] = (close.ewm(span=12).mean() - close.ewm(span=26).mean()) / close
    # label: does tomorrow close higher than today?
    f["target"] = (close.shift(-1) > close).astype(int)
    f = f.iloc[:-1]                                  # last day has no tomorrow
    f = f.replace([np.inf, -np.inf], np.nan).dropna()
    return f


def walk_forward(data, features=FEATURES, min_train=250, step=60):
    """Train only on the past, predict the next block, then roll forward."""
    proba = pd.Series(np.nan, index=data.index)
    for start in range(min_train, len(data), step):
        train = data.iloc[:start]
        test = data.iloc[start:start + step]
        model = XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            subsample=0.8, eval_metric="logloss",
        )
        model.fit(train[features], train["target"])
        proba.iloc[start:start + step] = model.predict_proba(test[features])[:, 1]
    return proba, model


if __name__ == "__main__":
    df = load_data("RELIANCE.NS", "5y")
    data = make_features(df)
    proba, last_model = walk_forward(data)

    idx = proba.dropna().index
    pred = (proba.loc[idx] > 0.5).astype(int)
    actual = data.loc[idx, "target"]

    print("Test days:", len(idx))
    print("Model accuracy:", round((pred == actual).mean() * 100, 2), "%")
    print("Always-predict-up accuracy:", round(actual.mean() * 100, 2), "%")

    print("\nFeature importance:")
    for name, imp in sorted(zip(FEATURES, last_model.feature_importances_),
                            key=lambda x: -x[1]):
        print(f"  {name}: {imp:.3f}")

    df_t = df.loc[idx]
    results = {
        "ML (XGBoost)": backtest(df_t, pred),
        "MA crossover": backtest(df_t, ma_crossover(df).loc[idx]),
    }
    for name, out in results.items():
        print(f"\n{name}")
        for k, v in metrics(out).items():
            print(f"  {k}: {v}")

    plt.figure(figsize=(10, 5))
    for name, out in results.items():
        plt.plot(out["equity"], label=name)
    plt.plot(results["ML (XGBoost)"]["buyhold"], label="Buy & hold")
    plt.title("ML vs MA crossover vs buy & hold (test period only)")
    plt.ylabel("Growth of 1 rupee")
    plt.legend()
    plt.tight_layout()
    plt.savefig("data/ml_signal.png")
    plt.show()