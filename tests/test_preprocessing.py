import pandas as pd

from sensor_anomaly import config as C
from sensor_anomaly.preprocessing import align_to_grid, clean


def test_clean_removes_duplicates_and_sentinels():
    ts = pd.Timestamp("2025-03-03 00:00:10")
    raw = pd.DataFrame(
        {
            "timestamp": [ts, ts, ts, ts],
            "sensor": ["rpm", "rpm", "flow_rate", "motor_current"],
            "value": [1480.0, 1480.0, -999.0, 500.0],  # duplicate, sentinel, out of range
        }
    )
    out, stats = clean(raw)
    assert len(out) == 1
    assert stats["duplicate_rows_removed"] == 1
    assert stats["sentinel_values_removed"] == 1
    assert stats["out_of_range_removed"] == 1


def test_alignment_one_row_per_minute_all_sensors(raw_sample):
    cleaned, _ = clean(raw_sample)
    grid = align_to_grid(cleaned)
    assert list(grid.columns) == C.SENSOR_NAMES
    assert (grid.index[1:] - grid.index[:-1]).unique().tolist() == [pd.Timedelta(minutes=1)]


def test_slow_sensor_forward_fill_is_bounded():
    # A 5-minute sensor must not be carried forward indefinitely.
    rows = [("2025-03-03 00:00:00", "valve_position", 50.0), ("2025-03-03 00:30:00", "valve_position", 60.0)]
    rows += [(f"2025-03-03 00:{m:02d}:00", "rpm", 1480.0) for m in range(0, 31)]
    df = pd.DataFrame(rows, columns=["timestamp", "sensor", "value"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    grid = align_to_grid(df)
    assert grid["valve_position"].iloc[3] == 50.0
    assert pd.isna(grid["valve_position"].iloc[15])
