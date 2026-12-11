import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "02_Dataset" / "pricing_data.csv"

data = pd.read_csv(DATA_PATH)

X = data[[
    "base_price",
    "demand",
    "inventory",
    "competitor_price",
    "season_factor"
]]

y = data["optimal_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

metrics = {
    "MAE": mean_absolute_error(y_test, predictions),
    "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
    "R2 Score": r2_score(y_test, predictions)
}

joblib.dump(model, BASE_DIR / "price_model.pkl")

with open(BASE_DIR / "model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("PricePulse model trained successfully!")
print("Model Evaluation:", metrics)