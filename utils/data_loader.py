import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import yfinance as yf
from datetime import datetime, timedelta
from backend.database import insert_historical_data, query_historical_data, init_db
from flask import Flask

app = Flask(__name__)
app.config["MONGO_URI"] = "mongodb://localhost:27017/forecast_db"
init_db(app)

def fetch_and_store(symbol):
    """Fetch historical OHLCV data and store/update in MongoDB."""
    existing = query_historical_data(symbol, "1900-01-01", datetime.today().strftime("%Y-%m-%d"))
    if existing:
        last_date = max([x['date'] for x in existing])
        start_date = (datetime.strptime(last_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    else:
        start_date = "2000-01-01"

    end_date = datetime.today().strftime("%Y-%m-%d")
    if start_date > end_date:
        print("No new data to fetch.")
        return

    df = yf.download(symbol, start=start_date, end=end_date)
    if df.empty:
        print("No data fetched from yfinance.")
        return

    for idx, row in df.iterrows():
        insert_historical_data(
            symbol=symbol,
            date=idx.strftime("%Y-%m-%d"),
            price=float(row['Close']),  # ✅ ensure scalar
            extra_data={
                "open": float(row['Open']),
                "high": float(row['High']),
                "low": float(row['Low']),
                "close": float(row['Close']),
                "volume": float(row['Volume'])
            }
        )
    print(f"Inserted/updated data for {symbol} from {start_date} to {end_date}")

if __name__ == "__main__":
    symbol = sys.argv[1] if len(sys.argv) > 1 else "BTC-USD"
    fetch_and_store(symbol)
