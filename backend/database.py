
from flask import current_app
from flask_pymongo import PyMongo #ignore 

mongo = None

def init_db(app):
    global mongo
    mongo = PyMongo(app)

def insert_historical_data(symbol, date, price, extra_data=None):
    """Insert new historical data into 'prices' collection."""
    data = {
        "symbol": symbol,
        "date": date,  # ISO format string or datetime object
        "price": price
    }
    if extra_data:
        data.update(extra_data)
    mongo.db.prices.insert_one(data)

def insert_forecast_result(symbol, forecast_date, predicted_price, model_name, extra_data=None):
    """Insert forecast result into 'forecasts' collection."""
    data = {
        "symbol": symbol,
        "forecast_date": forecast_date,
        "predicted_price": predicted_price,
        "model_name": model_name
    }
    if extra_data:
        data.update(extra_data)
    mongo.db.forecasts.insert_one(data)

def query_historical_data(symbol, start_date, end_date):
    """Query historical data by symbol and date range."""
    query = {
        "symbol": symbol,
        "date": {
            "$gte": start_date,
            "$lte": end_date
        }
    }
    return list(mongo.db.prices.find(query))