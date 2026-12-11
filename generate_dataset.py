import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 1200

data = pd.DataFrame({
    "base_price": np.random.uniform(100, 2000, n),
    "demand": np.random.randint(10, 500, n),
    "inventory": np.random.randint(5, 300, n),
    "competitor_price": np.random.uniform(100, 2000, n),
    "season_factor": np.random.uniform(0.8, 1.5, n)
})

data["optimal_price"] = (
    data["base_price"] * 0.5
    + data["competitor_price"] * 0.3
    + data["base_price"] * data["season_factor"] * 0.1
    + data["demand"] * 0.2
    - data["inventory"] * 0.1
    + np.random.normal(0, 10, n)
)

folder = os.path.join(os.path.dirname(__file__), "..", "02_Dataset")
os.makedirs(folder, exist_ok=True)

data.to_csv(os.path.join(folder, "pricing_data.csv"), index=False)

print("PricePulse dataset created successfully!")
print(data.head())