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


def test_extract_pit_loss_red_flag_filtered():
    """Red flag pit stops (gap > 120s between PitIn and PitOut) are excluded."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6 + ["VER"],
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 97.0, 80.0, 79.8, 81.0],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT, pd.NaT,
        ],
        "PitOutTime": [
            pd.NaT, pd.NaT, pd.NaT,
            pd.Timestamp("2024-06-23 15:10:00"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
    })
    result = extract_pit_loss(laps)
    # The huge gap (40 min) should be detected as red flag and skipped.
    # With no valid pit stops, should return 0.0
    assert result == 0.0


def test_extract_pit_loss_red_flag_filtered_out_lap():
    """Red flag detected via out-lap time > 360s."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6 + ["VER"],
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 500.0, 80.0, 79.8, 81.0],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT, pd.NaT,
        ],
    })
    result = extract_pit_loss(laps)
    # out_lap = 500.0 > 360 (MAX_PIT_PENALTY * 3) → red flag → skipped
    assert result == 0.0


def test_extract_pit_loss_red_flag_no_next_lap():
    """Red flag where next lap is missing (deleted) — in-lap penalty alone is excluded."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 5,
        "LapNumber": [1.0, 3.0, 4.0, 5.0, 6.0],   # lap 2 missing (deleted during red flag)
        "LapTime_seconds": [2500.0, 80.0, 79.0, 80.5, 79.5],
        "PitInTime": [
            pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT, pd.NaT,
        ],
    })
    result = extract_pit_loss(laps)
    # Lap 1 in-lap penalty = 2500 - median(80, 79, 80.5, 79.5) ≈ 2420 > 120 → excluded
    # No valid pit stops
    assert result == 0.0


def test_extract_pit_loss_keeps_normal_pit():
    """Normal pit stops still computed correctly with PitOutTime present."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 97.0, 80.0, 79.8],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
        "PitOutTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:22"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
    })
    result = extract_pit_loss(laps)
    assert 40.0 < result < 45.0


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


def test_extract_pit_loss_sc_lap_excluded():
    """Pit loss ignores in-laps and out-laps run under SC (TrackStatus != 1)."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "LapTime_seconds": [80.0, 79.5, 120.0, 115.0, 80.0, 79.8],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
        "TrackStatus": ["1", "1", "4", "4", "1", "1"],
    })
    result = extract_pit_loss(laps)
    # Pit lap 3 ran under SC (TrackStatus=4) → pit stop excluded → 0.0
    assert result == 0.0


def test_extract_pit_loss_sc_out_lap_excluded():
    """Pit loss excludes pit stops whose out-lap ran under SC."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 97.0, 80.0, 79.8],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
        "TrackStatus": ["1", "1", "1", "4", "1", "1"],
    })
    result = extract_pit_loss(laps)
    # Out-lap 4 ran under SC → excluded → 0.0
    assert result == 0.0


def test_extract_pit_loss_green_pit_kept():
    """Pit stops on all-green laps are still counted."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 97.0, 80.0, 79.8],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
        "TrackStatus": ["1", "1", "1", "1", "1", "1"],
    })
    result = extract_pit_loss(laps)
    assert 40.0 < result < 45.0
