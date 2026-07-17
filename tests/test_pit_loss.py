import pandas as pd
import numpy as np
from src.pit_loss import extract_pit_loss


def test_extract_pit_loss_basic():
    """Pit loss extracts correctly from simulated lap data with one pit stop."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 5,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 80.0, 79.8],
        "PitInTime": [pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"), pd.NaT, pd.NaT],
    })
    result = extract_pit_loss(laps)
    # Pit loss ≈ 105 - median(79.5, 80.0, 79.8) ≈ 105 - 79.8 ≈ 25.2
    assert 24.0 < result < 26.0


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
        "Driver": ["VER"] * 5 + ["HAM"] * 5,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0] * 2,
        "LapTime_seconds": [80.0, 79.5, 105.0, 80.0, 79.8,
                           81.0, 80.5, 107.0, 81.0, 80.8],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"), pd.NaT, pd.NaT,
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:05"), pd.NaT, pd.NaT,
        ],
    })
    result = extract_pit_loss(laps)
    assert 24.0 < result < 27.0
