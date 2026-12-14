import csv
from io import StringIO

from sim import MineSimulator, SENSORS, ZONES, status_of


def test_zone_and_sensor_configuration():
    assert ZONES == ["Barora", "Block II", "Govindpur", "Katras", "Sijua"]
    assert set(SENSORS) == {"methane_pct", "co_ppm", "temp_c", "dust_pm10", "vibration_mms"}


def test_status_levels():
    cfg = SENSORS["methane_pct"]
    assert status_of("methane_pct", 0.4, cfg) == 0
    assert status_of("methane_pct", 0.9, cfg) == 1
    assert status_of("methane_pct", 1.5, cfg) == 2


def test_simulator_step_returns_all_zones_and_sensors():
    sim = MineSimulator(seed=1)
    readings = sim.step()
    assert set(readings) == set(ZONES)
    for zone in ZONES:
        assert set(readings[zone]) == set(SENSORS)
        assert all(value >= 0 for value in readings[zone].values())


def test_manual_incident_ramps_methane():
    sim = MineSimulator(seed=42)
    before = sim.values["Barora"]["methane_pct"]
    sim.trigger_incident("Barora", duration=10)
    for _ in range(5):
        sim.step()
    assert sim.values["Barora"]["methane_pct"] > before


def test_zone_risk_is_bounded():
    sim = MineSimulator(seed=7)
    for zone in ZONES:
        risk = sim.zone_risk(zone)
        assert 0 <= risk <= 100


def test_forecast_and_zscore_exist():
    sim = MineSimulator(seed=3)
    for _ in range(30):
        sim.step()
    assert isinstance(sim.zscore("Barora", "methane_pct"), float)


def test_csv_export_contains_each_zone():
    sim = MineSimulator(seed=5)
    sim.step()
    text = sim.export_csv_text()
    rows = list(csv.DictReader(StringIO(text)))
    assert len(rows) == 5
    assert {row["zone"] for row in rows} == set(ZONES)


def test_isolation_forest_returns_zone_results():
    sim = MineSimulator(seed=9)
    for _ in range(30):
        sim.step()
    results = sim.detect_anomalies()
    assert set(results) == set(ZONES)
    assert all("is_anomaly" in result and "score" in result for result in results.values())
