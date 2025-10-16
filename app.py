from flask import Flask
from backend.database import init_db
from backend.routes import routes

app = Flask(__name__)
app.config["MONGO_URI"] = "mongodb://localhost:27017/forecast_db"
init_db(app)

# Import mongo after init_db(app)
from backend.database import mongo

# Test MongoDB connection
try:
    mongo.db.command("ping")
    print("MongoDB connected successfully!")
except Exception as e:
    print("MongoDB connection failed:", e)

# Register blueprint after app is defined
app.register_blueprint(routes)

@app.route("/")
def home():
    return "Welcome to the Stock/Crypto Forecast App!"

if __name__ == "__main__":
    app.run(debug=True)