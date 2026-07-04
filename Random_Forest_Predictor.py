"""Random Forest asset price predictor.

Predicts the NEXT-DAY price of any Yahoo Finance asset (stocks, ETFs,
crypto, FX, indices) from technical indicators such as simple moving
averages (SMA) and the relative strength index (RSI).

Design notes:
- The model predicts the next-day RETURN, not the raw price. A random
  forest can only output values inside the range it saw in training, so
  regressing on raw prices can never forecast new all-time highs.
  Predicting returns and reconstructing the price avoids that.
- All features are stationary (ratios, returns, oscillators) so the
  model generalizes across price regimes.
- The target is shifted by one day: today's indicators predict
  tomorrow's move (no look-ahead leakage).
- Evaluation uses a chronological train/test split and is compared
  against a naive "price doesn't change" baseline.
"""

import sys

import numpy as np
import pandas as pd
import yfinance as yf
from pandas.tseries.offsets import BDay
from sklearn.ensemble import RandomForestRegressor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QWidget,
    QPushButton, QLineEdit, QLabel, QHBoxLayout, QComboBox, QListWidget
)
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas
)
import matplotlib.pyplot as plt

AVAILABLE_FEATURES = [
    "Close_to_SMA_10",
    "Close_to_SMA_50",
    "Close_to_SMA_200",
    "SMA_50_to_SMA_200",
    "RSI_14",
    "Return_1d",
    "Return_5d",
    "Volatility_20",
    "Volume_Change",
]

DEFAULT_FEATURES = [
    "Close_to_SMA_10",
    "Close_to_SMA_50",
    "Close_to_SMA_200",
    "RSI_14",
    "Return_1d",
    "Volatility_20",
]

TARGET = "Target_Return"


# --------------------------------------------------------------------
# ML pipeline (GUI-independent, importable for testing/scripting)
# --------------------------------------------------------------------

def fetch_data(ticker, start_date, end_date):
    """Download OHLCV history for a ticker from Yahoo Finance."""
    data = yf.download(
        ticker, start=start_date, end=end_date,
        progress=False, auto_adjust=True,
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if data.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. Check the ticker symbol, "
            "date range, and your network connection."
        )
    return data


def compute_rsi(close, window=14):
    """Relative Strength Index using Wilder's smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window).mean()
    # If avg_loss is 0 (all gains), rs is inf and the formula gives 100.
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def add_features(data):
    """Add technical-indicator features and the next-day return target."""
    df = data.copy()
    close = df["Close"]

    for window in (10, 50, 200):
        df[f"Close_to_SMA_{window}"] = close / close.rolling(window).mean()
    df["SMA_50_to_SMA_200"] = (
        close.rolling(50).mean() / close.rolling(200).mean()
    )
    df["RSI_14"] = compute_rsi(close, window=14)
    df["Return_1d"] = close.pct_change()
    df["Return_5d"] = close.pct_change(5)
    df["Volatility_20"] = df["Return_1d"].rolling(20).std()
    df["Volume_Change"] = df["Volume"].pct_change().replace(
        [np.inf, -np.inf], np.nan
    )

    # Tomorrow's return, known only in hindsight -- this is the target.
    df[TARGET] = close.pct_change().shift(-1)
    return df


def make_model():
    return RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=5,
        max_features=0.5,
        random_state=42,
        n_jobs=-1,
    )


def run_pipeline(ticker, start_date, end_date, predictors, test_fraction=0.2):
    """Fetch data, train, evaluate on a held-out period, and predict the
    next trading day's price.

    Returns a dict with the test-set results, metrics, and next-day
    prediction.
    """
    raw = fetch_data(ticker, start_date, end_date)
    df = add_features(raw)

    labeled = df.dropna(subset=predictors + [TARGET])
    if len(labeled) < 250:
        raise ValueError(
            f"Only {len(labeled)} usable rows after indicator warm-up; "
            "need at least 250. Use a longer date range (the 200-day SMA "
            "alone consumes ~200 rows)."
        )

    split = int(len(labeled) * (1 - test_fraction))
    train, test = labeled.iloc[:split], labeled.iloc[split:].copy()

    model = make_model()
    model.fit(train[predictors], train[TARGET])

    test["Pred_Return"] = model.predict(test[predictors])
    # Row t predicts the close of day t+1.
    test["Pred_Close_Next"] = test["Close"] * (1 + test["Pred_Return"])
    test["Actual_Close_Next"] = test["Close"] * (1 + test[TARGET])

    err = test["Pred_Close_Next"] - test["Actual_Close_Next"]
    naive_err = test["Close"] - test["Actual_Close_Next"]  # "no change"
    metrics = {
        "mae": err.abs().mean(),
        "rmse": np.sqrt((err ** 2).mean()),
        "naive_mae": naive_err.abs().mean(),
        "directional_accuracy": (
            np.sign(test["Pred_Return"]) == np.sign(test[TARGET])
        ).mean(),
        "test_days": len(test),
    }

    # Refit on ALL labeled data before making the real forward prediction.
    final_model = make_model()
    final_model.fit(labeled[predictors], labeled[TARGET])

    last_row = df.dropna(subset=predictors).iloc[[-1]]
    next_return = final_model.predict(last_row[predictors])[0]
    last_close = float(last_row["Close"].iloc[0])
    next_price = last_close * (1 + next_return)
    next_date = (last_row.index[-1] + BDay(1))

    importances = dict(zip(predictors, final_model.feature_importances_))

    return {
        "test": test,
        "metrics": metrics,
        "last_close": last_close,
        "next_date": next_date,
        "next_return": next_return,
        "next_price": next_price,
        "importances": importances,
    }


# --------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------

class BacktestApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Random Forest Price Predictor")
        self.setGeometry(100, 100, 900, 700)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        layout = QVBoxLayout(self.central_widget)

        # Inputs
        input_layout = QHBoxLayout()
        layout.addLayout(input_layout)

        input_layout.addWidget(QLabel("Ticker:"))
        self.ticker_input = QLineEdit("AAPL")
        input_layout.addWidget(self.ticker_input)

        input_layout.addWidget(QLabel("Start Date:"))
        self.start_input = QLineEdit("2015-01-01")
        input_layout.addWidget(self.start_input)

        input_layout.addWidget(QLabel("End Date:"))
        self.end_input = QLineEdit(pd.Timestamp.today().strftime("%Y-%m-%d"))
        input_layout.addWidget(self.end_input)

        # Status label
        self.status_label = QLabel("Status: Ready")
        layout.addWidget(self.status_label)

        # Prediction display label
        self.prediction_label = QLabel("Next Day Prediction: --")
        self.prediction_label.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: green; "
            "padding: 10px; border: 2px solid green; border-radius: 5px;"
        )
        layout.addWidget(self.prediction_label)

        # Metrics display label
        self.metrics_label = QLabel("Backtest Metrics: --")
        layout.addWidget(self.metrics_label)

        # Predictor selection
        self.predictors = list(DEFAULT_FEATURES)
        self.predictors_label = QLabel()
        layout.addWidget(self.predictors_label)

        self.feature_dropdown = QComboBox()
        self.feature_dropdown.addItems(AVAILABLE_FEATURES)
        layout.addWidget(self.feature_dropdown)

        self.add_button = QPushButton("Add Predictor")
        self.add_button.clicked.connect(self.add_predictor)
        layout.addWidget(self.add_button)

        self.remove_button = QPushButton("Remove Predictor")
        self.remove_button.clicked.connect(self.remove_predictor)
        layout.addWidget(self.remove_button)

        self.predictor_list_widget = QListWidget()
        layout.addWidget(self.predictor_list_widget)
        self.update_predictors_view()

        self.run_button = QPushButton("Run Backtest")
        self.run_button.clicked.connect(self.run_backtest)
        layout.addWidget(self.run_button)

        # Plot area
        self.canvas = FigureCanvas(plt.figure())
        layout.addWidget(self.canvas)

    def add_predictor(self):
        selected_feature = self.feature_dropdown.currentText()
        if selected_feature not in self.predictors:
            self.predictors.append(selected_feature)
        self.update_predictors_view()

    def remove_predictor(self):
        """Remove the selected predictor from the list."""
        for item in self.predictor_list_widget.selectedItems():
            self.predictors.remove(item.text())
        self.update_predictors_view()

    def update_predictors_view(self):
        self.predictors_label.setText(
            "Selected Predictors: "
            + (", ".join(self.predictors) if self.predictors else "None")
        )
        self.predictor_list_widget.clear()
        self.predictor_list_widget.addItems(self.predictors)

    def set_status(self, text):
        self.status_label.setText(f"Status: {text}")
        QApplication.processEvents()  # repaint while the pipeline blocks

    def run_backtest(self):
        try:
            if not self.predictors:
                self.set_status("Error - select at least one predictor")
                return

            ticker = self.ticker_input.text().strip().upper()
            start_date = self.start_input.text().strip()
            end_date = self.end_input.text().strip()

            self.set_status(f"Fetching {ticker} and training model...")
            result = run_pipeline(
                ticker, start_date, end_date, list(self.predictors)
            )

            m = result["metrics"]
            self.prediction_label.setText(
                f"{ticker} prediction for "
                f"{result['next_date']:%Y-%m-%d}: "
                f"${result['next_price']:.2f} "
                f"({result['next_return']:+.2%} vs last close "
                f"${result['last_close']:.2f})"
            )
            self.metrics_label.setText(
                f"Backtest over last {m['test_days']} days -- "
                f"MAE: ${m['mae']:.2f} (naive no-change: "
                f"${m['naive_mae']:.2f}) | RMSE: ${m['rmse']:.2f} | "
                f"Directional accuracy: {m['directional_accuracy']:.1%}"
            )

            self.plot_results(ticker, result)
            self.set_status("Backtest completed successfully!")

        except Exception as e:
            self.set_status(f"Error - {e}")
            import traceback
            traceback.print_exc()

    def plot_results(self, ticker, result):
        """Plot actual vs predicted prices over the test period."""
        test = result["test"]
        self.canvas.figure.clear()
        ax = self.canvas.figure.add_subplot(111)

        # Predictions for day t+1 are made at row t; plot them on the
        # date they refer to so the curves line up.
        pred_dates = list(test.index[1:]) + [result["next_date"]]
        pred_prices = test["Pred_Close_Next"].tolist()

        ax.plot(test.index, test["Close"], label="Actual Price",
                color="blue", linewidth=2)
        ax.plot(pred_dates, pred_prices, label="Predicted Price",
                color="red", linestyle="--", linewidth=1.5)
        ax.scatter([result["next_date"]], [result["next_price"]],
                   color="green", s=100, zorder=5,
                   label=f"Next Day: ${result['next_price']:.2f}")
        ax.annotate(
            f"${result['next_price']:.2f}",
            xy=(result["next_date"], result["next_price"]),
            xytext=(10, 10), textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow",
                      alpha=0.7),
            arrowprops=dict(arrowstyle="->"),
        )

        ax.set_title(f"{ticker} -- Next-Day Price Forecast (Random Forest)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price (USD)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        self.canvas.figure.autofmt_xdate()
        self.canvas.figure.tight_layout()
        self.canvas.draw()


# Main entry point
if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = BacktestApp()
    main_window.show()
    sys.exit(app.exec())
