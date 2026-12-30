import os
import tempfile

import pandas as pd
import pytest

from sensor_anomaly import config as C

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test_alerts.db"


@pytest.fixture(scope="session")
def grid():
    return pd.read_csv(C.DATA_PROCESSED / "aligned_minutes.csv", index_col=0, parse_dates=True)


@pytest.fixture(scope="session")
def raw_sample():
    return pd.read_csv(C.DATA_RAW / "sensor_readings.csv", parse_dates=["timestamp"], nrows=20000)
