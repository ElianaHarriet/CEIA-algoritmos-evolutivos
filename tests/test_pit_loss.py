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


def test_extract_pit_loss_slow_circuit_stop_kept():
    """A normal pit stop on a slow circuit is not misread as a red flag.

    Regression: `_is_red_flag_pit` compared the lap-start `Time` difference
    against the ~120s pit-stop budget. On slow circuits the in-to-out lap-start
    gap (a full lap incl. pit lane) exceeds 120s, so valid stops were discarded
    (e.g. 70/73 stops at Spa, 39 at Silverstone). The red-flag threshold is now
    minutes-scale (MAX_PIT_PENALTY * 3).
    """
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        # Slow circuit: pit lap starts 00:00:00, out lap starts ~2:04 later
        # (a full lap incl. the pit lane). Lap times themselves are moderate.
        "LapTime_seconds": [100.0, 99.5, 124.0, 102.0, 100.0, 99.8],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
        "PitOutTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:25"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
        "Time": [
            pd.Timestamp("2024-06-23 14:00:00"), pd.Timestamp("2024-06-23 14:01:40"),
            pd.Timestamp("2024-06-23 14:03:20"), pd.Timestamp("2024-06-23 14:05:24"),
            pd.Timestamp("2024-06-23 14:07:04"), pd.Timestamp("2024-06-23 14:08:44"),
        ],
        "TrackStatus": ["1", "1", "1", "1", "1", "1"],
    })
    result = extract_pit_loss(laps)
    # The out-lap start is 124s after the pit lap start (> 120s pit budget)
    # but this is a legitimate slow-lap stop, not a red flag.
    # baseline = median(100, 99.5, 100, 99.8) = 99.9
    # in-lap penalty = 124 - 99.9 = 24.1 ; out-lap penalty = 102 - 99.9 = 2.1
    assert 20.0 < result < 30.0


def test_extract_pit_loss_red_flag_time_gap_filtered():
    """A minutes-scale lap-start gap (race stopped) is still a red flag."""
    laps = pd.DataFrame({
        "Driver": ["VER"] * 7,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "LapTime_seconds": [100.0, 99.5, 124.0, 102.0, 100.0, 99.8, 99.0],
        "PitInTime": [
            pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
            pd.NaT, pd.NaT, pd.NaT, pd.NaT,
        ],
        "PitOutTime": [
            pd.NaT, pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:40:00"),
            pd.NaT, pd.NaT, pd.NaT,
        ],
        "Time": [
            pd.Timestamp("2024-06-23 14:00:00"), pd.Timestamp("2024-06-23 14:01:40"),
            pd.Timestamp("2024-06-23 14:03:20"), pd.Timestamp("2024-06-23 14:15:00"),
            pd.Timestamp("2024-06-23 14:16:40"), pd.Timestamp("2024-06-23 14:18:20"),
            pd.Timestamp("2024-06-23 14:20:00"),
        ],
        "TrackStatus": ["1", "1", "1", "1", "1", "1", "1"],
    })
    result = extract_pit_loss(laps)
    # PitOut 14:30 -> 14:40 (10 min) → red flag via PitIn/PitOut gap, stop dropped.
    assert result == 0.0


def test_extract_pit_loss_does_not_cross_years():
    """With a `year` column, pit loss must never match laps from another year.

    Regression: when multiple seasons are concatenated, the next-lap lookup by
    (driver, LapNumber) used to match the out-lap from a different year, corrupting
    both the penalty and the SC/red-flag checks (e.g. Belgium pooled 2023+2024).
    """
    # 2023 pit at lap 3 is a clean stop: total = (105-79.9)+(97-79.9) = 42.2
    df_2023 = pd.DataFrame({
        "year": [2023] * 6,
        "Driver": ["VER"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 97.0, 80.0, 79.8],
        "PitInTime": [pd.NaT, pd.NaT, pd.Timestamp("2024-06-23 14:30:00"),
                      pd.NaT, pd.NaT, pd.NaT],
    })
    # 2024 has the same lap numbers but lap 4 is a red-flag (500s) out-lap.
    df_2024 = pd.DataFrame({
        "year": [2024] * 6,
        "Driver": ["VER"] * 6,
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "LapTime_seconds": [80.0, 79.5, 105.0, 500.0, 80.0, 79.8],
        "PitInTime": [pd.NaT, pd.NaT, pd.Timestamp("2024-08-25 14:30:00"),
                      pd.NaT, pd.NaT, pd.NaT],
    })
    laps = pd.concat([df_2024, df_2023], ignore_index=True)
    result = extract_pit_loss(laps)
    # Fixed: 2023's next-lap is its own lap 4 (97.0) → 42.2.
    # 2024's out-lap lap 4 (500s > 360) is its own red flag → excluded.
    # Buggy version: 2023's next-lap matched 2024's 500s lap → red flag → 0.0.
    assert 40.0 < result < 45.0
