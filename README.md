# Random Forest Asset Price Predictor

A desktop app that predicts the **next-day price of any tradable asset** — stocks, ETFs, crypto, FX — using a Random Forest trained on technical indicators like simple moving averages (SMA) and the Relative Strength Index (RSI).

Type in a ticker, pick your indicators, and get tomorrow's forecast alongside an honest backtest of how well the model actually performs.

## How it works

The model never predicts prices directly — it predicts the **next-day return** and reconstructs the price from it (`price × (1 + predicted return)`). This matters because a Random Forest can only output values it saw during training: trained on raw prices, it could never forecast a new all-time high. Returns don't have that ceiling.

Each training example pairs *today's* indicators with *tomorrow's* return, so the model never sees the future it's trying to predict. Evaluation uses a strict chronological split — trained on the oldest 80% of history, tested on the most recent 20% — because shuffling time-series data leaks future information into training.

### Features (all stationary — ratios and rates, never raw dollar values)

| Feature | What it captures |
|---|---|
| `Close_to_SMA_10 / 50 / 200` | Price relative to its short/medium/long-term trend |
| `SMA_50_to_SMA_200` | Trend alignment (golden-cross style signal) |
| `RSI_14` | Momentum oscillator with Wilder's smoothing |
| `Return_1d`, `Return_5d` | Recent momentum |
| `Volatility_20` | 20-day rolling standard deviation of returns |
| `Volume_Change` | Day-over-day trading volume change |

## Honest evaluation, built in

Daily prices are close to a random walk, so every backtest is benchmarked against the naive strategy of predicting "no change." The app reports:

- **MAE / RMSE** — average dollar error, shown next to the naive baseline's error
- **Directional accuracy** — how often the model calls up vs. down correctly (a coin flip is 50%)

Example result — AAPL, 539 held-out trading days: **56.6% directional accuracy**, MAE within a few cents of the naive baseline. That's a modest, honestly-measured edge — which is exactly what you should expect from daily price data.

## Installation

Requires Python 3.10+.

```bash
