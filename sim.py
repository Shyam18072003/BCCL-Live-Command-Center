"""Illustrative mine safety simulator. No official limits or real mine data."""

import csv
import math
import random
from datetime import datetime

import numpy as np
import requests

try:
    from sklearn.ensemble import IsolationForest
except ImportError:
    IsolationForest = None

ZONES = ["Barora", "Block II", "Govindpur", "Katras", "Sijua"]

SENSORS = {
    "methane_pct": {"base": 0.35, "noise": 0.04, "warn": 0.8, "crit": 1.2, "weight": 0.35},
    "co_ppm": {"base": 8.0, "noise": 1.2, "warn": 25.0, "crit": 50.0, "weight": 0.25},
    "temp_c": {"base": 28.0, "noise": 0.3, "warn": 32.0, "crit": 36.0, "weight": 0.15},
    "dust_pm10": {"base": 90.0, "noise": 10.0, "warn": 150.0, "crit": 250.0, "weight": 0.15},
    "vibration_mms": {"base": 2.0, "noise": 0.4, "warn": 5.0, "crit": 8.0, "weight": 0.10},
}


def status_of(sensor, value, thresholds=None):
    """Return 0=normal, 1=warning, 2=critical."""
    thresholds = thresholds or SENSORS[sensor]
    if value >= thresholds["crit"]:
        return 2
    if value >= thresholds["warn"]:
        return 1
    return 0


class MineSimulator:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        random.seed(seed)
        self.tick = 0
        self.incidents = {}
        self.history = {zone: {sensor: [] for sensor in SENSORS} for zone in ZONES}
        self.zone_offsets = {
            zone: (i - 2) * 0.08 for i, zone in enumerate(ZONES)
        }
        self.values = {}
        for zone in ZONES:
            temp_offset = self.zone_offsets[zone]
            self.values[zone] = {}
            for sensor, cfg in SENSORS.items():
                base = cfg["base"]
                if sensor == "temp_c":
                    base += temp_offset
                self.values[zone][sensor] = float(base)

    def trigger_incident(self, zone=None, duration=None):
        zone = zone or random.choice(ZONES)
        if zone not in ZONES:
            raise ValueError("Unknown zone")
        self.incidents[zone] = int(duration or random.randint(8, 16))

    def step(self):
        self.tick += 1
        result = {}
        for zone in ZONES:
            row = {}
            incident_left = self.incidents.get(zone, 0)
            incident_strength = min(1.0, incident_left / 8) if incident_left else 0.0

            for sensor, cfg in SENSORS.items():
                value = self.values[zone][sensor]
                base = cfg["base"]
                if sensor == "temp_c":
                    base += self.zone_offsets[zone]

                mean_force = 0.18 * (base - value)
                random_walk = self.rng.normal(0, cfg["noise"] * 0.55)
                if incident_left:
                    boosts = {
                        "methane_pct": 0.055,
                        "co_ppm": 1.35,
                        "temp_c": 0.32,
                        "dust_pm10": 6.0,
                    }
                    random_walk += boosts.get(sensor, 0.0) * incident_strength

                if random.random() < 0.008:
                    random_walk += cfg["noise"] * 4

                value = max(0.0, value + mean_force + random_walk)
                self.values[zone][sensor] = float(value)
                row[sensor] = float(value)
                self.history[zone][sensor].append(float(value))
                if len(self.history[zone][sensor]) > 120:
                    self.history[zone][sensor].pop(0)

            if incident_left:
                self.incidents[zone] = incident_left - 1
                if incident_left <= 1:
                    del self.incidents[zone]
            result[zone] = row
        return result

    def zone_risk(self, zone, methane_threshold=None, co_threshold=None):
        cfg = dict(SENSORS)
        if methane_threshold is not None:
            cfg["methane_pct"] = dict(cfg["methane_pct"], crit=methane_threshold)
        if co_threshold is not None:
            cfg["co_ppm"] = dict(cfg["co_ppm"], crit=co_threshold)

        worst = 0.0
        weighted = 0.0
        for sensor, settings in cfg.items():
            value = self.values[zone][sensor]
            base = settings["base"]
            critical = settings["crit"]
            normalized = (value - base) / max(critical - base, 1e-6)
            normalized = max(0.0, min(1.5, normalized))
            worst = max(worst, normalized)
            weighted += normalized * settings["weight"]
        return int(round(max(0, min(100, (0.6 * worst + 0.4 * weighted) * 100))))

    def forecast_eta(self, zone, sensor, within=20):
        series = self.history[zone][sensor][-40:]
        if len(series) < 12:
            return None
        y = np.asarray(series, dtype=float)
        x = np.arange(len(y))
        slope, intercept = np.polyfit(x, y, 1)
        noise = float(np.std(y))
        cfg = SENSORS[sensor]
        threshold = cfg["crit"]
        signal_threshold = max(noise * 0.08, cfg["noise"] * 0.15)
        if slope <= signal_threshold:
            return None
        ticks = (threshold - float(y[-1])) / slope
        if 0 < ticks <= within:
            return int(math.ceil(ticks))
        return None

    def zscore(self, zone, sensor, window=20):
        series = self.history[zone][sensor][-window:] 
        if len(series) < 5:
            return 0.0
        arr = np.asarray(series, dtype=float)
        mean = float(np.mean(arr[:-1]))
        std = float(np.std(arr[:-1]))
        if std < 1e-9:
            return 0.0
        return float((arr[-1] - mean) / std)

    def detect_anomalies(self, contamination=0.08):
        """Detect unusual multi-sensor readings across all zones."""
        if IsolationForest is None:
            return {zone: {"is_anomaly": False, "score": 0.0} for zone in ZONES}

        rows = []
        labels = []
        sensor_names = list(SENSORS)
        for zone in ZONES:
            series = []
            for sensor in sensor_names:
                values = self.history[zone][sensor][-30:]
                series.append(float(np.mean(values)) if values else float(self.values[zone][sensor]))
            rows.append(series)
            labels.append(zone)

        if len(rows) < 2:
            return {zone: {"is_anomaly": False, "score": 0.0} for zone in ZONES}

        features = np.asarray(rows, dtype=float)
        model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=42,
        )
        predictions = model.fit_predict(features)
        raw_scores = model.decision_function(features)

        results = {}
        for zone, prediction, score in zip(labels, predictions, raw_scores):
            results[zone] = {
                "is_anomaly": bool(prediction == -1),
                "score": float(score),
            }
        return results

    def export_csv(self, file_path="mine_readings.csv"):
        """Export the latest reading for each zone and sensor to CSV."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fieldnames = ["timestamp", "zone", *SENSORS]
        with open(file_path, "w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            for zone in ZONES:
                row = {"timestamp": timestamp, "zone": zone}
                row.update({sensor: self.values[zone][sensor] for sensor in SENSORS})
                writer.writerow(row)
        return file_path

    def export_csv_text(self):
        """Return latest readings as CSV text for downloads or tests."""
        from io import StringIO

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fieldnames = ["timestamp", "zone", *SENSORS]
        output = StringIO()
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for zone in ZONES:
            row = {"timestamp": timestamp, "zone": zone}
            row.update({sensor: self.values[zone][sensor] for sensor in SENSORS})
            writer.writerow(row)
        return output.getvalue()


def fetch_live_weather():
    """Fetch live weather and air quality for Dhanbad. Demo fallback on failure."""
    demo = {
        "live": False,
        "label": "DEMO WEATHER",
        "temperature_c": 31.0,
        "humidity_pct": 68,
        "precipitation_mm": 0.0,
        "wind_kph": 8.0,
        "rain_probability": [20] * 12,
        "rain_mm": [0.0] * 12,
        "pm10": 90.0,
        "pm2_5": 42.0,
        "us_aqi": 82,
        "source": "Open-Meteo demo fallback",
    }
    try:
        weather_url = (
            "https://api.open-meteo.com/v1/forecast"
            "?latitude=23.7957&longitude=86.4304"
            "&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m"
            "&hourly=precipitation_probability,precipitation"
            "&forecast_days=1&timezone=Asia%2FKolkata"
        )
        weather = requests.get(weather_url, timeout=8).json()
        if "current" not in weather:
            raise ValueError("Weather payload missing current data")

        air_url = (
            "https://air-quality-api.open-meteo.com/v1/air-quality"
            "?latitude=23.7957&longitude=86.4304"
            "&current=pm10,pm2_5,us_aqi&timezone=Asia%2FKolkata"
        )
        air = requests.get(air_url, timeout=8).json()
        if "current" not in air:
            raise ValueError("Air-quality payload missing current data")

        current = weather["current"]
        hourly = weather.get("hourly", {})
        rain_prob = hourly.get("precipitation_probability", [])[:12]
        rain_mm = hourly.get("precipitation", [])[:12]
        air_current = air["current"]

        return {
            "live": True,
            "label": "LIVE DATA",
            "temperature_c": float(current.get("temperature_2m", 31)),
            "humidity_pct": int(current.get("relative_humidity_2m", 68)),
            "precipitation_mm": float(current.get("precipitation", 0)),
            "wind_kph": float(current.get("wind_speed_10m", 8)),
            "rain_probability": rain_prob or [0] * 12,
            "rain_mm": rain_mm or [0.0] * 12,
            "pm10": float(air_current.get("pm10", 90)),
            "pm2_5": float(air_current.get("pm2_5", 42)),
            "us_aqi": int(air_current.get("us_aqi", 82)),
            "source": "Open-Meteo • Dhanbad",
        }
    except Exception as exc:
        demo["error"] = str(exc)
        return demo


def advisories(weather, simulator=None):
    advice = []
    rain_prob = weather.get("rain_probability", [])[:6]
    rain_6h = max(rain_prob) if rain_prob else 0
    if rain_6h >= 70:
        advice.append("Heavy rain is likely in the next 6 hours. Inspect drainage and delay exposed blasting work.")
    elif rain_6h >= 40:
        advice.append("Rain risk is moderate. Review drainage and keep emergency routes clear.")

    aqi = weather.get("us_aqi", 0)
    if aqi >= 150:
        advice.append("Air quality is unhealthy. Increase dust-control checks and provide respiratory protection guidance.")
    elif aqi >= 100:
        advice.append("AQI is elevated. Reduce unnecessary dust-generating activity and monitor ventilation.")

    if weather.get("temperature_c", 0) >= 36:
        advice.append("Heat risk is high. Use hydration breaks and monitor heat exposure.")

    if simulator:
        critical = []
        warnings = []
        for zone in ZONES:
            values = simulator.values[zone]
            for sensor, cfg in SENSORS.items():
                level = status_of(sensor, values[sensor])
                if level == 2:
                    critical.append(f"{zone} {sensor}")
                elif level == 1:
                    warnings.append(f"{zone} {sensor}")
        if critical:
            advice.append("Critical simulated sensors: " + ", ".join(critical[:4]) + ". Follow local mine emergency procedure.")
        elif warnings:
            advice.append("Elevated simulated readings detected. Verify sensors and increase patrol frequency.")

    if not advice:
        advice.append("No major weather or simulated-sensor concern is active. Continue normal monitoring.")
    return advice
