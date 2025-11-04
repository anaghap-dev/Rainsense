# app.py
import streamlit as st
import joblib
import numpy as np
import requests

st.set_page_config(page_title="RainSense 🌧️", layout="centered")

st.title("🌦️ RainSense — Local Rain Prediction AI")
st.write("Get instant prediction if it will rain soon based on live or manual weather data.")

# === Load the trained model ===
model = joblib.load("rain_model.pkl")

# === OpenWeatherMap API key (optional, for live data) ===
API_KEY = "0b39d2e77a334f564e52a90b40a6ceba"  # replace later

# === Option 1: Manual Input ===
st.subheader("🧮 Manual Weather Input")
temp = st.number_input("Temperature (°C)", 0, 50, 25)
humidity = st.number_input("Humidity (%)", 0, 100, 70)
pressure = st.number_input("Pressure (hPa)", 900, 1100, 1005)
cloud = st.number_input("Cloudiness (%)", 0, 100, 80)

if st.button("Predict Rain ☔"):
    data = np.array([[temp, humidity, pressure, cloud]])
    prediction = model.predict(data)[0]

    if prediction == 1:
        st.success("🌧️ Rain expected soon!")
    else:
        st.info("☀️ No rain likely in the near future.")

# === Option 2: Live Data (optional) ===
st.subheader("🌍 Get Live Weather from City Name")
city = st.text_input("Enter your city name")

if st.button("Fetch & Predict (Live Data)"):
    if city:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
        res = requests.get(url).json()

        if res.get("main"):
            temp = res["main"]["temp"]
            humidity = res["main"]["humidity"]
            pressure = res["main"]["pressure"]
            cloud = res["clouds"]["all"]

            st.write(f"**Temperature:** {temp}°C")
            st.write(f"**Humidity:** {humidity}%")
            st.write(f"**Pressure:** {pressure} hPa")
            st.write(f"**Cloudiness:** {cloud}%")

            data = np.array([[temp, humidity, pressure, cloud]])
            prediction = model.predict(data)[0]

            if prediction == 1:
                st.success("🌧️ Rain expected soon in your area!")
            else:
                st.info("☀️ No rain likely soon.")
        else:
            st.error("City not found. Please try again.")
