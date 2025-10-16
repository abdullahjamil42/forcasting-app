import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import numpy as np
from keras.models import Sequential
from keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class ARIMAForecaster:
    def __init__(self, order=(5, 1, 0)):
        self.order = order
        self.model = None
        self.fitted_model = None

    def fit(self, close_prices):
        """
        Fit ARIMA model to closing prices.
        :param close_prices: pandas Series, numpy array, or list of closing prices
        """
        if not isinstance(close_prices, pd.Series):
            close_prices = pd.Series(close_prices.flatten() if isinstance(close_prices, np.ndarray) else close_prices)
        self.model = ARIMA(close_prices, order=self.order)
        self.fitted_model = self.model.fit()

    def forecast(self, steps=5):
        """
        Generate forecasts for n future steps.
        :param steps: Number of future steps to forecast
        :return: pandas DataFrame with predicted values
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fit before forecasting.")
        forecast = self.fitted_model.forecast(steps=steps)
        return pd.DataFrame({'predicted_close': forecast})


class LSTMForecaster:
    def __init__(self, sequence_length=10, epochs=20, batch_size=16):
        self.sequence_length = sequence_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler = MinMaxScaler()

    def preprocess(self, close_prices):
        """
        Preprocess time series into sequences for LSTM.
        :param close_prices: pandas Series, numpy array, or list of closing prices
        :return: X, y arrays
        """
        if not isinstance(close_prices, np.ndarray):
            close_prices = np.array(close_prices).reshape(-1, 1)
        elif close_prices.ndim == 1:
            close_prices = close_prices.reshape(-1, 1)

        scaled = self.scaler.fit_transform(close_prices)
        X, y = [], []
        for i in range(len(scaled) - self.sequence_length):
            X.append(scaled[i:i+self.sequence_length])
            y.append(scaled[i+self.sequence_length])
        X, y = np.array(X), np.array(y)
        return X, y

    def build_model(self):
        """
        Build LSTM model.
        """
        model = Sequential()
        model.add(LSTM(50, activation='relu', input_shape=(self.sequence_length, 1)))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse')
        self.model = model

    def fit(self, close_prices):
        """
        Train LSTM model on historical prices.
        :param close_prices: pandas Series, numpy array, or list of closing prices
        """
        X, y = self.preprocess(close_prices)
        self.build_model()
        self.model.fit(X, y, epochs=self.epochs, batch_size=self.batch_size, verbose=0)

    def forecast(self, close_prices, steps=5):
        """
        Generate forecasts for n future steps.
        :param close_prices: pandas Series, numpy array, or list of closing prices
        :param steps: Number of future steps to forecast
        :return: pandas DataFrame with predicted values
        """
        # Ensure input is 2D
        if not isinstance(close_prices, np.ndarray):
            close_prices = np.array(close_prices).reshape(-1, 1)
        elif close_prices.ndim == 1:
            close_prices = close_prices.reshape(-1, 1)

        last_sequence = close_prices[-self.sequence_length:]
        scaled_seq = self.scaler.transform(last_sequence)

        preds = []
        seq = scaled_seq.copy()
        for _ in range(steps):
            pred = self.model.predict(seq.reshape(1, self.sequence_length, 1), verbose=0)
            preds.append(pred[0, 0])
            seq = np.vstack([seq[1:], pred])  # slide window forward

        preds = self.scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
        return pd.DataFrame({'predicted_close': preds})

def compare_forecast_performance(actual, arima_pred, lstm_pred):
    """
    Compare ARIMA and LSTM forecast performance using RMSE, MAE, and MAPE.
    Returns a dictionary of metrics instead of only printing.
    :param actual: array-like, actual test values
    :param arima_pred: array-like, ARIMA predicted values
    :param lstm_pred: array-like, LSTM predicted values
    :return: dict with metrics for ARIMA and LSTM
    """
    def mape(y_true, y_pred):
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    metrics = {}
    metrics['ARIMA'] = {
        'RMSE': mean_squared_error(actual, arima_pred, squared=False),
        'MAE': mean_absolute_error(actual, arima_pred),
        'MAPE': mape(actual, arima_pred)
    }
    metrics['LSTM'] = {
        'RMSE': mean_squared_error(actual, lstm_pred, squared=False),
        'MAE': mean_absolute_error(actual, lstm_pred),
        'MAPE': mape(actual, lstm_pred)
    }

    # Still print for debugging
    print("{:<10} {:<10} {:<10} {:<10}".format('Model', 'RMSE', 'MAE', 'MAPE'))
    for model, vals in metrics.items():
        print("{:<10} {:<10.4f} {:<10.4f} {:<10.2f}".format(
            model, vals['RMSE'], vals['MAE'], vals['MAPE']
        ))

    return metrics
