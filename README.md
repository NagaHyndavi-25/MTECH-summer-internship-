# Thunderstorm Forecast & MLflow Dashboard

Streamlit dashboard with live Open-Meteo weather data, hourly forecast charts, a coarse regional forecast-grid map, and MLflow experiment-tracking instructions.

## Important limitations
- This is a student research prototype, not an official warning system.
- Open-Meteo weather codes 95, 96 and 99 are used as forecast thunderstorm indicators. They are not lightning detections.
- The regional map samples a forecast grid. It is **not radar-based storm-cell tracking** and does not show measured storm paths.
- The included ML training dataset is synthetic demonstration data. Model probabilities and evaluation scores are not operationally meaningful. Replace it with verified historical observations and thunderstorm labels before academic evaluation.

## Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run dashboard
```bash
streamlit run app.py
```
The app fetches current conditions and hourly forecasts from Open-Meteo. Internet access is required.

## Train baseline and track with MLflow
```bash
python train.py
mlflow ui --backend-store-uri ./mlruns
```
Open the local MLflow URL shown in the terminal (usually http://127.0.0.1:5000).

## GitHub upload
```bash
git init
git add .
git commit -m "Add live thunderstorm forecast dashboard"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

## Research next steps
1. Obtain quality-controlled weather observations and verified lightning/thunderstorm event labels.
2. Define forecast lead time and location/time matching rules.
3. Use chronological train/validation/test splits.
4. Evaluate recall, precision, F1, PR-AUC, calibration and false-alarm rate.
5. For actual storm-motion tracking, integrate suitable radar or georeferenced lightning observations; do not infer storm tracks from a few forecast grid points.
