from django.shortcuts import render
import pandas as pd
import joblib
import requests

from .models import Prediction


# ==========================
# Load Model
# ==========================

model = joblib.load("model/flood_model.pkl")
label_encoder = joblib.load("model/label_encoder.pkl")

API_KEY = "f2043891b336d1e00919f33adaf1278c"


# ==========================
# Home
# ==========================

def home(request):

    result = None
    explanation = None
    weather_data = None

    if request.method == "POST":

        city = request.POST["city"]

        url = (
            f"https://api.openweathermap.org/data/2.5/forecast"
            f"?q={city}&appid={API_KEY}&units=metric"
        )

        response = requests.get(url)

        if response.status_code != 200:
            return render(
                request,
                "index.html",
                {"error": "Invalid City Name"}
            )

        data = response.json()

        forecast = data["list"][0]

        # ==========================
        # Weather Data
        # ==========================

        temperature = forecast["main"]["temp"]

        humidity = forecast["main"]["humidity"]

        pressure = forecast["main"]["pressure"]

        wind_speed = forecast["wind"]["speed"] * 3.6

        rainfall = forecast.get(
            "rain",
            {}
        ).get(
            "3h",
            0
        )

        latitude = data["city"]["coord"]["lat"]
        longitude = data["city"]["coord"]["lon"]

        # ==========================
        # ML Input
        # ==========================

        input_data = pd.DataFrame(
            [[
                rainfall,
                temperature,
                wind_speed,
                pressure,
                humidity,
                latitude,
                longitude
            ]],
            columns=[
                "rainfall",
                "avg_temp",
                "wind_speed",
                "air_pressure",
                "humidity",
                "latitude",
                "longitude"
            ]
        )

        # ==========================
        # Prediction
        # ==========================

        prediction = model.predict(input_data)[0]

        risk = label_encoder.inverse_transform(
            [prediction]
        )[0]

        result = risk + " Flood Risk"

        # ==========================
        # Explanation
        # ==========================

        if risk == "High":

            explanation = (
                "Heavy rainfall and adverse weather "
                "conditions indicate high flood risk."
            )

        elif risk == "Moderate":

            explanation = (
                "Moderate weather conditions indicate "
                "possible flood risk."
            )

        else:

            explanation = (
                "Current weather conditions indicate "
                "low flood probability."
            )

        # ==========================
        # Display
        # ==========================

        weather_data = {

            "city": city,
            "temperature": round(temperature, 2),
            "rainfall": round(rainfall, 2),
            "wind_speed": round(wind_speed, 2),
            "pressure": pressure,
            "humidity": humidity,
            "latitude": latitude,
            "longitude": longitude

        }

        # ==========================
        # Save Prediction
        # ==========================

        Prediction.objects.create(

            city=city,

            temperature=temperature,

            rainfall=rainfall,

            wind_speed=wind_speed,

            pressure=pressure,

            humidity=humidity,

            latitude=latitude,

            longitude=longitude,

            prediction=result

        )

    total_predictions = Prediction.objects.count()

    high_risk = Prediction.objects.filter(
        prediction="High Flood Risk"
    ).count()

    moderate_risk = Prediction.objects.filter(
        prediction="Moderate Flood Risk"
    ).count()

    low_risk = Prediction.objects.filter(
        prediction="Low Flood Risk"
    ).count()

    recent_predictions = Prediction.objects.order_by(
        "-created_at"
    )[:5]

    return render(
        request,
        "index.html",
        {

            "result": result,
            "explanation": explanation,
            "weather_data": weather_data,

            "total_predictions": total_predictions,
            "high_risk": high_risk,
            "moderate_risk": moderate_risk,
            "low_risk": low_risk,

            "recent_predictions": recent_predictions

        }
    )