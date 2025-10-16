import pytest
from flask import Flask
from backend.database import init_db, insert_historical_data, query_historical_data
from models.forecasting_model import ARIMAForecaster, LSTMForecaster, compare_forecast_performance
import pandas as pd
import numpy as np


# ----------------------------
# Flask app fixture
# ----------------------------
@pytest.fixture
def app():
    app = Flask(__name__)
    app.config["MONGO_URI"] = "mongodb://localhost:27017/test_db"
    init_db(app)
    yield app

# ----------------------------
# MongoDB tests
# ----------------------------
def test_insert_and_query_mongo(app):
    symbol = "TEST"
    insert_historical_data(symbol, "2025-10-01", 100, {"open": 95, "high": 105, "low": 90, "close": 100, "volume": 1000})
    results = query_historical_data(symbol, "2025-10-01", "2025-10-01")
    assert len(results) > 0
    assert results[0]['symbol'] == symbol
    assert results[0]['price'] == 100

# ----------------------------
# ARIMA forecast test
# ----------------------------
def test_arima_forecast():
    close_prices = pd.Series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109])
    forecaster = ARIMAForecaster(order=(2,1,0))
    forecaster.fit(close_prices)
    forecast_df = forecaster.forecast(steps=3)
    assert len(forecast_df) == 3
    assert 'predicted_close' in forecast_df.columns

# ----------------------------
# LSTM forecast test
# ----------------------------
def test_lstm_forecast():
    close_prices = np.arange(100, 120)
    forecaster = LSTMForecaster(sequence_length=5, epochs=1)
    forecaster.fit(close_prices)
    forecast_df = forecaster.forecast(close_prices, steps=2)
    assert len(forecast_df) == 2
    assert 'predicted_close' in forecast_df.columns

# ----------------------------
# Flask route test
# ----------------------------
def test_flask_route_status(app):
    with app.test_client() as client:
        @app.route('/test')
        def test():
            return "OK", 200
        response = client.get('/test')
        assert response.status_code == 200

# ----------------------------
# Optional: Standalone forecast printing
# ----------------------------
if __name__ == "__main__":
    # Example data
    close_prices = np.array([100, 101, 102, 103, 104, 105, 106, 107, 108, 109])

    # ARIMA forecast
    arima_forecaster = ARIMAForecaster(order=(2,1,0))
    arima_forecaster.fit(close_prices)
    arima_forecast = arima_forecaster.forecast(steps=3)
    print("ARIMA Forecast:")
    print(arima_forecast)

    # LSTM forecast
    lstm_forecaster = LSTMForecaster(sequence_length=5, epochs=5)
    lstm_forecaster.fit(close_prices)
    lstm_forecast = lstm_forecaster.forecast(close_prices, steps=3)
    print("\nLSTM Forecast:")
    print(lstm_forecast)

    # Performance metrics
    metrics = compare_forecast_performance(
        actual=close_prices[-3:],
        arima_pred=arima_forecast['predicted_close'].values,
        lstm_pred=lstm_forecast['predicted_close'].values
    )
    print("\nPerformance Metrics:")
    print(metrics)
