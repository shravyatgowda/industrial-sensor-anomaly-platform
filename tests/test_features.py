import numpy as np

from sensor_anomaly import config as C
from sensor_anomaly.features import compute_features, feature_names


def test_feature_columns_stable(grid):
    f = compute_features(grid.iloc[:200])
    assert list(f.columns) == feature_names()
    assert not f.isna().any().any()


def test_features_are_causal(grid):
    """Changing future data must not change past features."""
    a = grid.iloc[:300].copy()
    b = a.copy()
    b.iloc[200:] *= 1.5
    fa, fb = compute_features(a), compute_features(b)
    np.testing.assert_allclose(fa.iloc[:200].to_numpy(), fb.iloc[:200].to_numpy())


def test_buffer_features_match_batch_features(grid):
    """The API's 60-minute buffer must reproduce the batch value for the last row."""
    full = compute_features(grid.iloc[:500])
    for end in (120, 300, 499):
        buf = compute_features(grid.iloc[end - C.BUFFER_MINUTES + 1 : end + 1])
        np.testing.assert_allclose(buf.iloc[-1].to_numpy(), full.iloc[end].to_numpy(), rtol=1e-9, atol=1e-9)
