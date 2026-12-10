import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Reproducible data
np.random.seed(42)

# Generate realistic parking data
rows = []

for _ in range(5000):

    hour = np.random.randint(6, 23)
    day_of_week = np.random.randint(0, 7)

    is_weekend = 1 if day_of_week >= 5 else 0
    is_holiday = np.random.randint(0, 2)

    temperature = np.random.uniform(20, 40)
    rainfall = np.random.uniform(0, 20)

    nearby_event = np.random.randint(0, 2)

    # Simulated demand pattern
    demand = 100

    # Morning demand
    if 8 <= hour <= 10:
        demand += 100

    # Evening peak
    if 17 <= hour <= 21:
        demand += 220

    # Weekend
    if is_weekend:
        demand += 80

    # Holiday
    if is_holiday:
        demand += 60

    # Event
    if nearby_event:
        demand += 120

    # Rain reduces parking demand
    demand -= rainfall * 2

    # Random variation
    demand += np.random.normal(0, 30)

    # Parking capacity = 500
    occupancy = min(max(demand, 20), 500)

    rows.append([
        hour,
        day_of_week,
        is_weekend,
        is_holiday,
        temperature,
        rainfall,
        nearby_event,
        occupancy
    ])

columns = [
    "hour",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "temperature",
    "rainfall",
    "nearby_event",
    "occupancy"
]

df = pd.DataFrame(rows, columns=columns)

df.to_csv("parking_data.csv", index=False)

# Features
X = df.drop("occupancy", axis=1)

# Target
y = df["occupancy"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ML model
model = RandomForestRegressor(
    n_estimators=150,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluation
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model trained successfully!")
print("MAE:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Save model
with open("parking_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved as parking_model.pkl")