import sys
import pandas as pd
from pandas.tseries.offsets import BDay
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QWidget,
    QPushButton, QLineEdit, QLabel, QHBoxLayout, QComboBox, QListWidget
)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas
)
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import yfinance as yf
import numpy as np

class BacktestApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Backtesting App")
        self.setGeometry(100, 100, 800, 600)
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        layout = QVBoxLayout(self.central_widget)
        
        # Inputs
        input_layout = QHBoxLayout()
        layout.addLayout(input_layout)
        
        self.ticker_label = QLabel("Ticker:")
        self.ticker_input = QLineEdit("AAPL")
        input_layout.addWidget(self.ticker_label)
        input_layout.addWidget(self.ticker_input)
        
        self.start_label = QLabel("Start Date:")
        self.start_input = QLineEdit("2015-01-01")
        input_layout.addWidget(self.start_label)
        input_layout.addWidget(self.start_input)
        
        self.end_label = QLabel("End Date:")
        self.end_input = QLineEdit("2024-01-01")
        input_layout.addWidget(self.end_label)
        input_layout.addWidget(self.end_input)
        
        # Status label
        self.status_label = QLabel("Status: Ready")
        layout.addWidget(self.status_label)
        
        # Prediction display label
        self.prediction_label = QLabel("Next Day Prediction: --")
        self.prediction_label.setStyleSheet("font-size: 16px; font-weight: bold; color: green; padding: 10px; border: 2px solid green; border-radius: 5px;")
        layout.addWidget(self.prediction_label)
        
        self.predictors = []
        self.predictors_label = QLabel("Selected Predictors: None")
        layout.addWidget(self.predictors_label)
        
        # Dropdown Menu for Feature Selection
        self.feature_dropdown = QComboBox()
        self.feature_dropdown.addItems([
            "SMA_50", "SMA_200", "Close_to_SMA_50", 
            "Close_to_SMA_200", "RSI", "Price_Change"
        ])
        layout.addWidget(self.feature_dropdown)
        
        # Add Button
        self.add_button = QPushButton("Add Predictor")
        self.add_button.clicked.connect(self.add_predictor)
        layout.addWidget(self.add_button)
        
        # Remove Button
        self.remove_button = QPushButton("Remove Predictor")
        self.remove_button.clicked.connect(self.remove_predictor)
        layout.addWidget(self.remove_button)
        
        # List to display current predictors
        self.predictor_list_widget = QListWidget()
        layout.addWidget(self.predictor_list_widget)
        
        # Button
        self.run_button = QPushButton("Run Backtest")
        self.run_button.clicked.connect(self.run_backtest)
        layout.addWidget(self.run_button)
        
        # Plot area
        self.canvas = FigureCanvas(plt.figure())
        layout.addWidget(self.canvas)
    
    def add_predictor(self):
        selected_feature = self.feature_dropdown.currentText()
        if selected_feature not in self.predictors:  # Prevent duplicates
            self.predictors.append(selected_feature)
        self.update_predictors_view()
    
    def remove_predictor(self):
        """Remove the selected predictor from the list."""
        selected_items = self.predictor_list_widget.selectedItems()
        if selected_items:
            for item in selected_items:
                self.predictors.remove(item.text())
                self.predictor_list_widget.takeItem(self.predictor_list_widget.row(item))
            self.update_predictors_view()
    
    def update_predictors_view(self):
        """Update the predictors label and list widget."""
        self.predictors_label.setText(f"Selected Predictors: {', '.join(self.predictors) if self.predictors else 'None'}")
        self.predictor_list_widget.clear()
        self.predictor_list_widget.addItems(self.predictors)
    
    def fetch_data(self, ticker, start_date, end_date):
        """Fetch historical data for the given ticker."""
        try:
            print(f"Attempting to fetch data for {ticker}...")
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            
            if data.empty:
                print(f"Warning: No data returned for {ticker}")
                print("Generating sample data for demonstration...")
                return self.generate_sample_data(start_date, end_date)
            
            print(f"Successfully downloaded {len(data)} data points for {ticker}")
            return data
            
        except Exception as e:
            print(f"Error fetching data for {ticker}: {str(e)}")
            print("This might be due to:")
            print("- Network connectivity issues")
            print("- Yahoo Finance API problems")
            print("- Firewall or proxy settings")
            print("\nGenerating sample data for demonstration...")
            return self.generate_sample_data(start_date, end_date)
    
    def generate_sample_data(self, start_date, end_date):
        """Generate sample stock data for demonstration when API fails."""
        # Create date range
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        dates = pd.date_range(start=start, end=end, freq='D')
        
        # Generate realistic stock price data
        np.random.seed(42)  # For reproducible results
        
        # Start with a base price
        base_price = 100.0
        prices = [base_price]
        
        # Generate price movements with some trend and volatility
        for i in range(1, len(dates)):
            # Daily return with slight upward trend and volatility
            daily_return = np.random.normal(0.0005, 0.02)  # 0.05% daily growth, 2% volatility
            new_price = prices[-1] * (1 + daily_return)
            prices.append(new_price)
        
        # Create DataFrame
        data = pd.DataFrame({
            'Open': [p * (1 + np.random.normal(0, 0.005)) for p in prices],
            'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
            'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
            'Close': prices,
            'Volume': np.random.randint(1000000, 10000000, len(dates))
        }, index=dates)
        
        print(f"Generated {len(data)} sample data points")
        return data

    def feature_engineering(self, data):
        """Add features for backtesting."""
        data['SMA_50'] = data['Close'].rolling(window=50).mean()
        data['SMA_200'] = data['Close'].rolling(window=200).mean()
        data['Close_to_SMA_50'] = data['Close'] / data['SMA_50']
        data['Close_to_SMA_200'] = data['Close'] / data['SMA_200']
        data['Price_Change'] = data['Close'].pct_change()
        
        def calculate_rsi(data, column="Close", window=14):
            delta = data[column].diff()  
            gain = delta.where(delta > 0, 0)  
            loss = -delta.where(delta < 0, 0)  
            avg_gain = gain.rolling(window=window, min_periods=1).mean()
            avg_loss = loss.rolling(window=window, min_periods=1).mean()
            rs = avg_gain / avg_loss  # Relative Strength
            rsi = 100 - (100 / (1 + rs))  # RSI formula
            return rsi
        
        data['RSI'] = calculate_rsi(data)
        return data.dropna()

    def train_model(self, train, predictors):
        """Train a Random Forest model."""
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(train[predictors], train["Close"])
        return model

    def run_backtest(self):
        """Run the backtesting process."""
        try:
            self.status_label.setText("Status: Starting backtest...")
            ticker = self.ticker_input.text()
            start_date = self.start_input.text()
            end_date = self.end_input.text()
            
            print(f"Starting backtest for {ticker} from {start_date} to {end_date}")
            
            # Check if predictors are selected
            if not self.predictors:
                print("Error: No predictors selected. Please add at least one predictor.")
                self.status_label.setText("Status: Error - No predictors selected")
                return
            
            print(f"Using predictors: {self.predictors}")
            
            # Fetch data
            print("Fetching data...")
            self.status_label.setText("Status: Fetching data...")
            data = self.fetch_data(ticker, start_date, end_date)
            
            if data.empty:
                print("Error: No data retrieved and sample generation failed.")
                self.status_label.setText("Status: Error - No data available")
                return
                
            print(f"Retrieved {len(data)} data points")
            
            self.status_label.setText("Status: Processing data...")
            data = self.feature_engineering(data)
            print(f"After feature engineering: {len(data)} data points")
            
            # Define predictors
            predictors = self.predictors 
            
            # Check if we have enough data
            if len(data) < 300:  # Need at least 300 points for training + testing
                print(f"Error: Not enough data. Need at least 300 points, got {len(data)}")
                self.status_label.setText("Status: Error - Insufficient data")
                return
            
            # Split data for backtest
            train = data.iloc[:-100]
            test = data.iloc[-100:]
            
            print(f"Training on {len(train)} points, testing on {len(test)} points")
            
            # Check if all predictors exist in the data
            missing_predictors = [p for p in predictors if p not in data.columns]
            if missing_predictors:
                print(f"Error: Missing predictors in data: {missing_predictors}")
                self.status_label.setText("Status: Error - Missing predictors")
                return
            
            # Train model
            print("Training model...")
            self.status_label.setText("Status: Training model...")
            model = self.train_model(train, predictors)
            test["Predictions"] = model.predict(test[predictors])
            
            # Predict next day's price
            print("Predicting next day's price...")
            last_date = data.index[-1]
            if isinstance(last_date, pd.Timestamp):
                next_day = pd.date_range(start=last_date + BDay(1), periods=1, freq=BDay())
            else:
                next_day = pd.date_range(start=pd.Timestamp.now() + BDay(1), periods=1, freq=BDay())
            
            next_day_data = pd.DataFrame(index=next_day)
            
            for predictor in predictors:
                # Use the last known value of each predictor
                next_day_data[predictor] = data[predictor].iloc[-1]
            
            next_day_prediction = model.predict(next_day_data[predictors])[0]
            
            # Create extended data for plotting (including next day)
            extended_test = pd.concat([test, next_day_data])
            extended_test.loc[next_day_data.index, "Predictions"] = next_day_prediction
            extended_test.loc[next_day_data.index, "Close"] = None
            
            print(f"Next day's predicted price: ${next_day_prediction:.2f}")
            
            # Update the prediction label
            self.prediction_label.setText(f"Next Day Prediction: ${next_day_prediction:.2f}")
            
            print("Plotting results...")
            self.status_label.setText("Status: Generating plot...")
            # Plot results
            self.plot_results(extended_test, next_day_prediction)
            self.status_label.setText("Status: Backtest completed successfully!")
            print("Backtest completed successfully!")
            
        except Exception as e:
            print(f"Error during backtest: {str(e)}")
            self.status_label.setText(f"Status: Error - {str(e)}")
            import traceback
            traceback.print_exc()

    def plot_results(self, test, next_day_prediction):
        """Plot actual vs predicted prices."""
        try:
            # Clear the previous plot
            self.canvas.figure.clear()
            ax = self.canvas.figure.add_subplot(111)
            
            actual = test.dropna(subset=["Close"])
            future = test.loc[test["Close"].isna()]  
            
            if not actual.empty:
                ax.plot(actual.index, actual["Close"], label="Actual Price", color="blue", linewidth=2)
            
            if not test.empty:
                ax.plot(test.index, test["Predictions"], label="Predicted Price", color="red", linestyle="--", linewidth=2)
            
            if not future.empty:
                # Highlight the next day prediction
                ax.scatter(future.index, future["Predictions"], color="green", s=100, zorder=5, 
                          label=f"Next Day Prediction: ${next_day_prediction:.2f}")
                ax.axhline(y=next_day_prediction, color='green', linestyle=':', alpha=0.7, 
                          label=f"Predicted Price: ${next_day_prediction:.2f}")
        
            ax.set_title("Stock Price Prediction - Next Day Forecast")
            ax.set_xlabel("Date")
            ax.set_ylabel("Price (USD)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add text annotation for the prediction
            if not future.empty:
                ax.annotate(f'${next_day_prediction:.2f}', 
                           xy=(future.index[0], next_day_prediction),
                           xytext=(10, 10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
            
            self.canvas.draw()
            print("Plot updated successfully")
            
        except Exception as e:
            print(f"Error during plotting: {str(e)}")
            import traceback
            traceback.print_exc()

# Main entry point
if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = BacktestApp()
    main_window.show()
    sys.exit(app.exec())