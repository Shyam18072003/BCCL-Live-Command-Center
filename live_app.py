import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sim import ZONES, SENSORS, MineSimulator, fetch_live_weather, advisories, status_of

st.set_page_config(page_title="BCCL Live Command Center", page_icon="⛏", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] { font-family: Inter, "Segoe UI", sans-serif; }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
.hero {display:flex; align-items:center; justify-content:space-between; margin-bottom:12px;}
.hero h1 {margin:0; font-size:2.05rem; letter-spacing:-0.02em;}
.hero p {margin:4px 0 0 0; color:#94a3b8;}
.badge-live,.badge-demo {border-radius:999px; padding:8px 13px; font-weight:800; font-size:.78rem; letter-spacing:.08em;}
.badge-live {color:#a7f3d0; background:rgba(16,185,129,.16); border:1px solid rgba(16,185,129,.5); animation:pulse 1.8s infinite;}
.badge-demo {color:#fde68a; background:rgba(245,158,11,.14); border:1px solid rgba(245,158,11,.45);}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(16,185,129,.35)}70%{box-shadow:0 0 0 8px rgba(16,185,129,0)}100%{box-shadow:0 0 0 0 rgba(16,185,129,0)}}
.card {background:linear-gradient(145deg,#111d32,#0d1728); border:1px solid #1e2e47; border-radius:14px; padding:15px; box-shadow:0 8px 24px rgba(0,0,0,.12);}
.kpi-label {color:#94a3b8; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em;}
.kpi-value {font-size:1.55rem; font-weight:800; margin-top:4px;}
.zone-card {background:#101b2e; border:1px solid #223552; border-radius:14px; padding:13px; min-height:145px;}
.zone-card.alert {border-color:#f59e0b; box-shadow:inset 0 3px #f59e0b;}
.zone-card.critical {border-color:#ef4444; box-shadow:inset 0 3px #ef4444;}
.zone-name {font-weight:750; font-size:1.02rem;}
.risk-score {font-size:1.7rem; font-weight:850;}
.early {color:#94a3b8; font-size:.82rem; min-height:38px;}
.sensor-card {background:#101b2e; border:1px solid #223552; border-radius:12px; padding:12px; min-height:105px;}
.sensor-name {color:#94a3b8; font-size:.74rem; text-transform:uppercase;}.sensor-value {font-size:1.25rem;font-weight:800;margin:4px 0}.normal{color:#34d399}.warn{color:#fbbf24}.critical{color:#fb7185}
.advice {background:rgba(61,184,255,.07);border-left:3px solid #3db8ff;border-radius:8px;padding:10px 12px;margin:6px 0}
[data-testid="stSidebar"] {background:#0d1728; border-right:1px solid #1e2e47;}
</style>
""", unsafe_allow_html=True)

if "sim" not in st.session_state:
    st.session_state.sim = MineSimulator(seed=int(time.time()) % 10000)
    st.session_state.history = {zone: [] for zone in ZONES}
    st.session_state.alerts = []
    st.session_state.previous_levels = {zone: {sensor: 0 for sensor in SENSORS} for zone in ZONES}
    for _ in range(25):
        st.session_state.sim.step()

if "weather" not in st.session_state:
    st.session_state.weather = fetch_live_weather()

@st.cache_data(ttl=300)
def get_weather():
    return fetch_live_weather()

with st.sidebar:
    st.title("Controls")
    refresh_s = st.slider("Refresh interval (seconds)", 2, 20, 5)
    focus_zone = st.selectbox("Focus zone", ZONES, index=0)
    st.divider()
    st.subheader("Manual incident")
    incident_zone = st.selectbox("Incident zone", ZONES, index=0, key="incident_zone")
    if st.button("Trigger gas build-up", type="primary"):
        st.session_state.sim.trigger_incident(incident_zone, duration=10)
        st.toast(f"Incident triggered in {incident_zone}")
    st.download_button(
        "Download latest readings CSV",
        data=st.session_state.sim.export_csv_text(),
        file_name="mine_readings.csv",
        mime="text/csv",
    )
    st.divider()
    st.subheader("Sensor thresholds")
    methane_warn = st.slider("Methane warning %", 0.4, 2.0, 0.8, 0.1)
    methane_crit = st.slider("Methane critical %", 0.6, 3.0, 1.2, 0.1)
    co_warn = st.slider("CO warning ppm", 10, 100, 25, 5)
    co_crit = st.slider("CO critical ppm", 30, 200, 50, 5)
    st.caption("Weather is real live data; mine sensors are simulated.")

threshold_overrides = {
    "methane_pct": {"base": SENSORS["methane_pct"]["base"], "noise": SENSORS["methane_pct"]["noise"], "warn": methane_warn, "crit": methane_crit, "weight": 0.35},
    "co_ppm": {"base": SENSORS["co_ppm"]["base"], "noise": SENSORS["co_ppm"]["noise"], "warn": co_warn, "crit": co_crit, "weight": 0.25},
}

@st.fragment(run_every=refresh_s)
def live_dashboard():
    sim = st.session_state.sim
    tick_values = sim.step()

    now = datetime.now().strftime("%H:%M:%S")
    for zone in ZONES:
        st.session_state.history[zone].append(tick_values[zone]["methane_pct"])
        st.session_state.history[zone] = st.session_state.history[zone][-120:]

        for sensor in SENSORS:
            cfg = threshold_overrides.get(sensor, SENSORS[sensor])
            level = status_of(sensor, tick_values[zone][sensor], cfg)
            previous = st.session_state.previous_levels[zone][sensor]
            if level > previous:
                names = {1: "WARNING", 2: "CRITICAL"}
                st.session_state.alerts.insert(0, {
                    "Time": now, "Zone": zone, "Type": names[level],
                    "Message": f"{sensor.replace('_', ' ')} escalated to {names[level].lower()}",
                })
            st.session_state.previous_levels[zone][sensor] = level

            z = sim.zscore(zone, sensor)
            if abs(z) >= 3.0:
                st.session_state.alerts.insert(0, {
                    "Time": now, "Zone": zone, "Type": "ANOMALY",
                    "Message": f"{sensor.replace('_', ' ')} z-score {z:.1f}",
                })

    anomaly_results = sim.detect_anomalies()
    for zone, anomaly in anomaly_results.items():
        if anomaly["is_anomaly"]:
            st.session_state.alerts.insert(0, {
                "Time": now,
                "Zone": zone,
                "Type": "ANOMALY",
                "Message": f"IsolationForest anomaly score {anomaly['score']:.3f}",
            })

    st.session_state.alerts = st.session_state.alerts[:50]
    st.session_state.weather = get_weather()
    weather = st.session_state.weather

    badge = "LIVE DATA" if weather["live"] else "DEMO WEATHER"
    badge_class = "badge-live" if weather["live"] else "badge-demo"
    st.markdown(f'''<div class="hero"><div><h1>⛏ BCCL Live Command Center</h1><p>Dhanbad mine operations • simulated sensors • {weather["source"]}</p></div><div class="{badge_class}">{badge}</div></div>''', unsafe_allow_html=True)

    zone_status = []
    peak_methane = 0.0
    peak_temp = 0.0
    for zone in ZONES:
        risk = sim.zone_risk(zone, methane_threshold=methane_crit, co_threshold=co_crit)
        zone_status.append(risk)
        peak_methane = max(peak_methane, sim.values[zone]["methane_pct"])
        peak_temp = max(peak_temp, sim.values[zone]["temp_c"])

    alert_zones = sum(1 for z in zone_status if z >= 60)
    rain_next_6 = max(weather["rain_probability"][:6], default=0)
    kpis = [
        ("Zones in alert", str(alert_zones), "#fbbf24"),
        ("Peak methane", f"{peak_methane:.2f}%", "#fb7185"),
        ("Peak temperature", f"{peak_temp:.1f}°C", "#f97316"),
        ("AQI", str(weather["us_aqi"]), "#3db8ff"),
        ("Rain next 6h", f"{rain_next_6}%", "#60a5fa"),
        ("Sensor count", "25", "#34d399"),
    ]
    cols = st.columns(6)
    for col, (label, value, color) in zip(cols, kpis):
        col.markdown(f'<div class="card"><div class="kpi-label">{label}</div><div class="kpi-value" style="color:{color}">{value}</div></div>', unsafe_allow_html=True)

    st.write("")
    zone_cols = st.columns(5)
    for col, zone in zip(zone_cols, ZONES):
        risk = sim.zone_risk(zone, methane_threshold=methane_crit, co_threshold=co_crit)
        vals = sim.values[zone]
        levels = [status_of(s, vals[s], threshold_overrides.get(s, SENSORS[s])) for s in SENSORS]
        eta = []
        for sensor in ("methane_pct", "co_ppm", "dust_pm10"):
            ticks = sim.forecast_eta(zone, sensor)
            if ticks:
                eta.append(f"{sensor.split('_')[0]} in ~{ticks} ticks")
        if 2 in levels:
            cls, warning = "critical", "Critical simulated reading"
        elif 1 in levels:
            cls, warning = "alert", "Elevated—check sensor"
        elif eta:
            cls, warning = "alert", "Early warning: " + eta[0]
        else:
            cls, warning = "", "Stable • no active warning"
        col.markdown(f'<div class="zone-card {cls}"><div class="zone-name">{zone}</div><div class="risk-score">{risk}</div><div style="color:#94a3b8;font-size:.75rem">RISK SCORE / 100</div><div class="early">{warning}</div></div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([2.2, 1])
    with left:
        st.subheader("Live methane — all zones")
        fig = go.Figure()
        colors = ["#3db8ff", "#34d399", "#fbbf24", "#a78bfa", "#fb7185"]
        for zone, color in zip(ZONES, colors):
            history = sim.history[zone]["methane_pct"][-120:]
            fig.add_trace(go.Scatter(y=history, mode="lines", name=zone, line=dict(color=color, width=2)))
        fig.add_hline(y=methane_warn, line_dash="dash", line_color="#fbbf24", annotation_text="Warning")
        fig.add_hline(y=methane_crit, line_dash="dash", line_color="#fb7185", annotation_text="Critical")
        fig.update_layout(height=340, margin=dict(l=10,r=10,t=25,b=10), paper_bgcolor="#0b1220", plot_bgcolor="#0b1220", legend=dict(orientation="h"), font=dict(color="#e6edf7"), xaxis=dict(title="Ticks", gridcolor="#1e2e47"), yaxis=dict(title="Methane %", gridcolor="#1e2e47"))
        st.plotly_chart(fig, width="stretch", alt="Live methane readings for all five mine zones")

    with right:
        st.subheader("Risk gauge")
        risk = sim.zone_risk(focus_zone, methane_threshold=methane_crit, co_threshold=co_crit)
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=risk, number={"suffix":""}, gauge={"axis":{"range":[0,100]}, "bar":{"color":"#3db8ff"}, "steps":[{"range":[0,60],"color":"#163832"},{"range":[60,80],"color":"#4a3a18"},{"range":[80,100],"color":"#4a1d28"}], "threshold":{"line":{"color":"#fb7185","width":3},"thickness":.75,"value":80}}))
        gauge.update_layout(height=270, margin=dict(l=20,r=20,t=20,b=20), paper_bgcolor="#0b1220", font=dict(color="#e6edf7"))
        st.plotly_chart(gauge, width="stretch", alt=f"Risk gauge for {focus_zone}")

    st.subheader(f"Sensor overview • {focus_zone}")
    sensor_cols = st.columns(5)
    units = {"methane_pct":"%","co_ppm":" ppm","temp_c":"°C","dust_pm10":" µg/m³","vibration_mms":" mm/s"}
    for col, sensor in zip(sensor_cols, SENSORS):
        cfg = threshold_overrides.get(sensor, SENSORS[sensor])
        value = sim.values[focus_zone][sensor]
        level = status_of(sensor, value, cfg)
        cls = "normal" if level == 0 else ("warn" if level == 1 else "critical")
        col.markdown(f'<div class="sensor-card"><div class="sensor-name">{sensor.replace("_", " ")}</div><div class="sensor-value {cls}">{value:.2f}{units[sensor]}</div><div style="color:#64748b;font-size:.75rem">warn {cfg["warn"]} • crit {cfg["crit"]}</div></div>', unsafe_allow_html=True)

    bottom_left, bottom_right = st.columns([1.15, 1])
    with bottom_left:
        st.subheader("12-hour rain probability")
        rain_fig = go.Figure(go.Bar(x=[f"+{i+1}h" for i in range(12)], y=weather["rain_probability"][:12], marker_color="#3db8ff"))
        rain_fig.update_layout(height=250, margin=dict(l=10,r=10,t=10,b=10), paper_bgcolor="#0b1220", plot_bgcolor="#0b1220", font=dict(color="#e6edf7"), xaxis=dict(gridcolor="#1e2e47"), yaxis=dict(title="Probability %", range=[0,100], gridcolor="#1e2e47"))
        st.plotly_chart(rain_fig, width="stretch", alt="Rain probability forecast for the next 12 hours")

    with bottom_right:
        st.subheader("Alert log")
        if st.session_state.alerts:
            st.dataframe(pd.DataFrame(st.session_state.alerts), width="stretch", hide_index=True, height=250, alt="Recent sensor escalation and anomaly alerts")
        else:
            st.info("No escalation alerts yet")

    st.subheader("Advisories")
    for item in advisories(weather, sim):
        st.markdown(f'<div class="advice">{item}</div>', unsafe_allow_html=True)

live_dashboard()
