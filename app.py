from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
with open("parking_model.pkl", "rb") as file:
    model = pickle.load(file)

PARKING_CAPACITY = 500


def get_demand_level(occupancy):

    percentage = (occupancy / PARKING_CAPACITY) * 100

    if percentage < 40:
        return "LOW"

    elif percentage < 70:
        return "MEDIUM"

    elif percentage < 90:
        return "HIGH"

    else:
        return "CRITICAL"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    hour = int(data["hour"])
    day_of_week = int(data["day_of_week"])
    temperature = float(data["temperature"])
    rainfall = float(data["rainfall"])

    is_holiday = int(data["is_holiday"])
    nearby_event = int(data["nearby_event"])

    is_weekend = 1 if day_of_week >= 5 else 0

    input_data = pd.DataFrame([{
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "temperature": temperature,
        "rainfall": rainfall,
        "nearby_event": nearby_event
    }])

    # Prediction
    predicted_occupancy = model.predict(input_data)[0]

    predicted_occupancy = round(
        min(max(predicted_occupancy, 0), PARKING_CAPACITY)
    )

    available_spaces = PARKING_CAPACITY - predicted_occupancy

    demand_level = get_demand_level(predicted_occupancy)

    occupancy_percentage = round(
        (predicted_occupancy / PARKING_CAPACITY) * 100,
        2
    )

    return jsonify({
        "predicted_occupancy": predicted_occupancy,
        "available_spaces": available_spaces,
        "occupancy_percentage": occupancy_percentage,
        "demand_level": demand_level
    })


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)