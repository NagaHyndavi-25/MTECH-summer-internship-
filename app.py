from pathlib import Path
import json
import requests
import pandas as pd
import streamlit as st
import pydeck as pdk

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "thunderstorm_model.joblib"
DATA_PATH = ROOT / "data" / "sample_weather.csv"

st.set_page_config(page_title="Thunderstorm Forecast Dashboard", page_icon="⛈️", layout="wide")

st.title("⛈️ Thunderstorm Forecast & MLflow Dashboard")
st.caption("Live Open-Meteo weather • regional forecast-footprint view • ML experiment tracking")

st.warning(
    "Research prototype only. This dashboard is not an official warning service. "
    "The bundled ML dataset is synthetic; its model probability is illustrative, not a validated forecast."
)

with st.sidebar:
    st.header("Location")
    place = st.text_input("Location label", "Tuni, Andhra Pradesh")
    lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=17.35, step=0.01, format="%.4f")
    lon = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=82.55, step=0.01, format="%.4f")
    st.caption("Edit coordinates to explore another location.")
    st.divider()
    st.header("Regional view")
    radius = st.slider("Grid radius (degrees)", 0.05, 0.50, 0.15, 0.05)
    grid_n = st.select_slider("Grid density", options=[3, 5], value=3)
    lead_hour = st.slider("Forecast lead hour", 0, 23, 3)

@st.cache_data(ttl=900, show_spinner=False)
def get_weather(latitude, longitude):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,rain,showers,snowfall,weather_code,cloud_cover,pressure_msl,surface_pressure,wind_speed_10m,wind_direction_10m,wind_gusts_10m",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation_probability,precipitation,weather_code,cloud_cover,pressure_msl,wind_speed_10m,wind_direction_10m,cape",
        "forecast_days": 2,
        "timezone": "auto"
    }
    response = requests.get(url, params=params, timeout=25)
    response.raise_for_status()
    return response.json()

def weather_label(code):
    if code in (95, 96, 99):
        return "Thunderstorm"
    labels = {
        0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle",
        53: "Moderate drizzle", 55: "Dense drizzle", 61: "Slight rain",
        63: "Moderate rain", 65: "Heavy rain", 71: "Slight snow",
        73: "Moderate snow", 75: "Heavy snow", 80: "Rain showers",
        81: "Moderate rain showers", 82: "Violent rain showers",
    }
    return labels.get(code, f"Weather code {code}")

def is_thunder(code):
    return int(code) in (95, 96, 99)

try:
    with st.spinner("Fetching live weather and hourly forecast..."):
        data = get_weather(lat, lon)
except Exception as exc:
    st.error(f"Could not retrieve live weather. Check your internet connection and coordinates. Details: {exc}")
    st.stop()

current = data.get("current", {})
units = data.get("current_units", {})
hourly = data.get("hourly", {})
times = hourly.get("time", [])
forecast = pd.DataFrame({
    "time": pd.to_datetime(times),
    "temperature_c": hourly.get("temperature_2m", []),
    "humidity_pct": hourly.get("relative_humidity_2m", []),
    "precipitation_probability_pct": hourly.get("precipitation_probability", []),
    "precipitation_mm": hourly.get("precipitation", []),
    "weather_code": hourly.get("weather_code", []),
    "cloud_cover_pct": hourly.get("cloud_cover", []),
    "pressure_hpa": hourly.get("pressure_msl", []),
    "wind_speed_kmh": hourly.get("wind_speed_10m", []),
    "cape_j_kg": hourly.get("cape", [])
})

st.subheader(f"Live conditions — {place}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Temperature", f"{current.get('temperature_2m', '—')} °C")
c2.metric("Humidity", f"{current.get('relative_humidity_2m', '—')} %")
c3.metric("Wind speed", f"{current.get('wind_speed_10m', '—')} km/h")
c4.metric("Cloud cover", f"{current.get('cloud_cover', '—')} %")
c5, c6, c7, c8 = st.columns(4)
code = current.get("weather_code")
c5.metric("Weather", weather_label(int(code)) if code is not None else "—")
c6.metric("Pressure", f"{current.get('pressure_msl', '—')} hPa")
c7.metric("Precipitation", f"{current.get('precipitation', '—')} mm")
c8.metric("Wind gusts", f"{current.get('wind_gusts_10m', '—')} km/h")

st.caption(f"Provider observation time: {current.get('time', 'not supplied')} • Weather data supplied by Open-Meteo.")

st.divider()
st.subheader("Hourly forecast")
if not forecast.empty:
    display = forecast.head(24).set_index("time")
    left, right = st.columns(2)
    with left:
        st.markdown("**Temperature (°C)**")
        st.line_chart(display[["temperature_c"]])
        st.markdown("**Precipitation probability (%)**")
        st.area_chart(display[["precipitation_probability_pct"]])
    with right:
        st.markdown("**Wind speed (km/h)**")
        st.line_chart(display[["wind_speed_kmh"]])
        st.markdown("**CAPE (J/kg)**")
        st.line_chart(display[["cape_j_kg"]])
    thunder_hours = forecast[forecast["weather_code"].apply(is_thunder)]
    if len(thunder_hours):
        st.warning("Open-Meteo's forecast weather codes indicate thunderstorm conditions at these forecast times:")
        st.dataframe(thunder_hours[["time", "precipitation_probability_pct", "precipitation_mm", "cape_j_kg"]], use_container_width=True)
    else:
        st.info("No thunderstorm weather codes are present in this point forecast period. This does not guarantee that storms will not occur.")

st.divider()
st.subheader("Regional thunderstorm forecast footprint")
st.write(
    "The map samples forecast weather codes at a small grid of nearby coordinates. "
    "It is a coarse forecast footprint, not radar-based storm-cell tracking or a measured lightning map."
)
if st.button("Load regional forecast grid", type="primary"):
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)] if grid_n == 3 else [
        (a, b) for a in range(-2, 3) for b in range(-2, 3)
    ]
    points = [(lat + a * radius / (grid_n // 2), lon + b * radius / (grid_n // 2)) for a, b in offsets]
    lats = ",".join(f"{p[0]:.5f}" for p in points)
    lons = ",".join(f"{p[1]:.5f}" for p in points)
    try:
        params = {
            "latitude": lats, "longitude": lons,
            "hourly": "weather_code,precipitation_probability,precipitation,cape",
            "forecast_days": 2, "timezone": "auto"
        }
        r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=40)
        r.raise_for_status()
        payload = r.json()
        if isinstance(payload, dict):
            payload = [payload]
        rows = []
        for i, item in enumerate(payload):
            h = item.get("hourly", {})
            idx = min(lead_hour, len(h.get("time", [])) - 1)
            if idx < 0:
                continue
            wcode = int(h["weather_code"][idx])
            rows.append({
                "latitude": points[i][0], "longitude": points[i][1],
                "time": h["time"][idx], "weather_code": wcode,
                "condition": weather_label(wcode),
                "thunderstorm_code": is_thunder(wcode),
                "precipitation_probability_pct": h.get("precipitation_probability", [None])[idx],
                "precipitation_mm": h.get("precipitation", [None])[idx],
                "cape_j_kg": h.get("cape", [None])[idx]
            })
        grid = pd.DataFrame(rows)
        if not grid.empty:
            grid["status"] = grid["thunderstorm_code"].map({True: "Thunderstorm code", False: "No thunderstorm code"})
            st.dataframe(grid, use_container_width=True)
            grid["color"] = grid["thunderstorm_code"].map(lambda v: [220, 55, 55, 190] if v else [50, 140, 210, 150])
            layer = pdk.Layer(
                "ScatterplotLayer", data=grid, get_position="[longitude, latitude]",
                get_fill_color="color", get_radius=4500, pickable=True, stroked=True,
                get_line_color=[255, 255, 255, 220], line_width_min_pixels=1
            )
            view = pdk.ViewState(latitude=lat, longitude=lon, zoom=7, pitch=0)
            st.pydeck_chart(pdk.Deck(
                layers=[layer], initial_view_state=view,
                tooltip={"text": "{condition}\\nTime: {time}\\nPrecipitation probability: {precipitation_probability_pct}%\\nCAPE: {cape_j_kg} J/kg"}
            ))
            st.caption("Red = forecast weather code 95/96/99. Blue = other forecast weather codes. Colors do not represent official alert levels.")
        else:
            st.info("No regional grid records were returned.")
    except Exception as exc:
        st.error(f"Regional forecast request failed: {exc}")
else:
    st.info("Select “Load regional forecast grid” to sample the surrounding forecast area.")

st.divider()
st.subheader("MLflow experiment tracking")
st.markdown(
    "Train the sample model with `python train.py`, then open MLflow in a separate terminal using "
    "`mlflow ui --backend-store-uri ./mlruns`. The MLflow UI is normally available at "
    "`http://127.0.0.1:5000` on your computer."
)
if MODEL_PATH.exists():
    st.success("A local trained model file was found.")
else:
    st.info("No trained model file found yet. Run `python train.py` to create the baseline model.")

if DATA_PATH.exists():
    with st.expander("View bundled sample data"):
        sample = pd.read_csv(DATA_PATH)
        st.caption("Synthetic example records only — not observed weather.")
        st.dataframe(sample.head(20), use_container_width=True)

st.caption("Weather API: Open-Meteo. Forecast availability and variables depend on provider coverage. Use official meteorological services for warnings.")
