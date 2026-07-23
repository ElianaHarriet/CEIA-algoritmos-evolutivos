import pandas as pd
import numpy as np
from src.pit_loss import extract_pit_loss


def test_extract_pit_loss_basic():
    """Pit loss = in-lap penalty + out-lap penalty."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 97.0, 80.0, 79.8],
        "PitInTime": [pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
                      pd.NaT, pd.NaT, pd.NaT],
    })
    result = extract_pit_loss(laps)
    # baseline = median(80.0, 79.5, 80.0, 79.8) = 79.9
    # in-lap penalty = 105.0 - 79.9 = 25.1
    # out-lap penalty = 97.0 - 79.9 = 17.1
    # total = 42.2
    assert 40.0 < result < 45.0


def test_extract_pit_loss_no_pit_stops():
    """Returns 0.0 when there are no pit stops."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 3,
        "LapNumber": [1.0, 2.0, 3.0],
        "LapTime_seconds": [80.0, 79.5, 79.8],
        "PitInTime": [pd.NaT, pd.NaT, pd.NaT],
    })
    assert extract_pit_loss(laps) == 0.0


def test_extract_pit_loss_multiple_drivers():
    """Averages pit loss across all drivers."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6 + ["HAM"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] * 2,
        "LapTime_seconds": [80.0, 79.5, 105.0, 97.0, 80.0, 79.8,
                           81.0, 80.5, 107.0, 98.0, 81.0, 80.8],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT,
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:05"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
    })
    result = extract_pit_loss(laps)
    # VER baseline = median(80.0, 79.5, 80.0, 79.8) = 79.9, total = (105-79.9)+(97-79.9) = 42.2
    # HAM baseline = median(81.0, 80.5, 81.0, 80.8) = 80.9, total = (107-80.9)+(98-80.9) = 43.2
    # median(42.2, 43.2) ≈ 42.7
    assert 40.0 < result < 45.0
