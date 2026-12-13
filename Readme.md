# Project 03: Trading Lab

A simulated stock exchange, an honest backtester and an ML signal, with an interactive dashboard.

**Live demo:** [add your Streamlit link]

## What it does
1. **Order book engine:** matches buy and sell orders with price-time priority (heaps).
2. **Market simulation:** random traders generate trades, price and spread.
3. **Backtester:** replays NSE data with fees and a one-day execution delay (no look-ahead).
4. **ML signal:** XGBoost predicts next-day direction, tested with walk-forward validation.
5. **Dashboard:** Streamlit and Plotly.

## Results
- Simulation: [X] trades from 3,000 orders, average spread [X].
- MA crossover vs buy and hold on [stock]: [X]% vs [X]%, Sharpe [X], max drawdown [X]%.
- ML model accuracy: [X]% vs [X]% for always-predict-up.
- Conclusion: [one honest sentence, for example "the model did not beat buy and hold after costs"].

## Screenshots
![Simulation](screenshots/simulation.png)
![Backtest](screenshots/backtest.png)
![ML](screenshots/ml.png)

## Run it yourself
git clone [your repo link]
cd project-03
pip install -r requirements.txt
streamlit run app.py

## Tests
python -m pytest

## What I learned
- How an order book matches orders
- Why look-ahead bias ruins backtests
- Why walk-forward testing matters
- Why daily price direction is hard to predict

## Next steps
C++ matching engine, news sentiment (FinBERT), reinforcement learning market maker.

*Educational project. Not investment advice.*