import numpy as np
import pandas as pd

MAX_PIT_PENALTY = 120.0

# BUG FIX (2026-08-15): Cross-year lap contamination.
# When concatenating multi-year laps (e.g., 2023+2024 Spa), the original
# code searched for the next lap (LapNumber + 1) across ALL years of the
# driver. This could grab the out-lap from a DIFFERENT SEASON, corrupting
# the pit loss calculation (and SC/red-flag checks). Now we filter by
# `pit_row["year"]` before searching (line 72).
#
# BUG FIX (2026-08-15): Red-flag threshold too tight on slow circuits.
# The original check `elapsed > MAX_PIT_PENALTY` (120s) compared the
# lap-start timestamp delta (in-lap start → out-lap start), which on
# slow circuits (Spa, Silverstone, Interlagos...) naturally exceeds 120s
# because the out-lap includes a full racing lap + pit lane. This caused
# 70/73 valid stops at Spa 2023-24 to be discarded. Fix: raised threshold
# to `MAX_PIT_PENALTY * 3` (360s) so only true red-flag gaps (>5 min)
# are filtered. See `_is_red_flag_pit` lines 30-33.


def _is_red_flag_pit(pit_row, next_lap) -> bool:
    out_lap = next_lap.iloc[0] if len(next_lap) > 0 else None
    if out_lap is None:
        return False

    pit_lap_num = pit_row["LapNumber"]
    out_lap_num = out_lap["LapNumber"]
    if out_lap_num != pit_lap_num + 1:
        return True

    pit_in = pit_row.get("PitInTime", pd.NaT)
    pit_out = out_lap.get("PitOutTime", pd.NaT)
    if pd.notna(pit_out) and pd.notna(pit_in):
        delta = (pit_out - pit_in).total_seconds()
        if delta > MAX_PIT_PENALTY:
            return True

    # `Time` is the lap-start timestamp: the out-lap start minus the in-lap
    # start is roughly one full lap (incl. the pit lane), which on slow
    # circuits exceeds the ~120s pit-stop budget. Only a red flag (race
    # stopped, several minutes gap) should trigger here.
    # FIX: raised threshold from MAX_PIT_PENALTY to MAX_PIT_PENALTY * 3
    # (360s) to avoid discarding valid stops on slow circuits (Spa etc.).
    pit_time = pit_row.get("Time", pd.NaT)
    out_time = out_lap.get("Time", pd.NaT)
    if pd.notna(out_time) and pd.notna(pit_time):
        elapsed = (out_time - pit_time).total_seconds()
        if elapsed > MAX_PIT_PENALTY * 3:
            return True

    out_lap_time = out_lap.get("LapTime_seconds", None)
    if out_lap_time is not None and pd.notna(out_lap_time):
        if out_lap_time > MAX_PIT_PENALTY * 3:
            return True

    pit_lap_time = pit_row.get("LapTime_seconds", None)
    if pit_lap_time is not None and pd.notna(pit_lap_time):
        if pit_lap_time > MAX_PIT_PENALTY * 3:
            return True

    return False


def _is_green_lap(lap_row) -> bool:
    """True when the lap did not run under SC/VSC/red/yellow flags.

    FastF1 TrackStatus codes: "1"=all clear, "4"=SC, "5"=red flag,
    "6"=VSC, "2"=yellow. Laps under any non-green status are not a clean
    measure of pit loss (times are inflated by the neutralization).
    """
    ts = lap_row.get("TrackStatus", "1")
    if ts is None or pd.isna(ts):
        return True
    return str(ts) == "1"


def extract_pit_loss(laps: pd.DataFrame) -> float:
    pit_laps = laps[laps["PitInTime"].notna()].copy()
    if len(pit_laps) == 0:
        return 0.0

    losses = []
    for _, pit_row in pit_laps.iterrows():
        driver = pit_row["Driver"]
        pit_lap_num = pit_row["LapNumber"]
        driver_laps = laps[laps["Driver"] == driver]
        # CRITICAL FIX: filter by year to avoid cross-season contamination
        # (next lap could be from different year with same LapNumber)
        if "year" in laps.columns:
            driver_laps = driver_laps[driver_laps["year"] == pit_row["year"]]
        driver_laps = driver_laps.sort_values("LapNumber")

        if pd.isna(pit_lap_num):
            continue

        non_pit = driver_laps[driver_laps["PitInTime"].isna()]
        if len(non_pit) < 3:
            continue

        green_non_pit = non_pit[non_pit.apply(_is_green_lap, axis=1)]
        baseline = green_non_pit["LapTime_seconds"].median()

        if not _is_green_lap(pit_row):
            continue
        in_lap_penalty = pit_row["LapTime_seconds"] - baseline

        next_lap = driver_laps[driver_laps["LapNumber"] == pit_lap_num + 1]
        if len(next_lap) == 0:
            if in_lap_penalty <= MAX_PIT_PENALTY:
                losses.append(in_lap_penalty)
            continue

        if _is_red_flag_pit(pit_row, next_lap):
            continue
        if len(next_lap) > 0 and not _is_green_lap(next_lap.iloc[0]):
            continue

        out_lap_penalty = next_lap.iloc[0]["LapTime_seconds"] - baseline

        losses.append(in_lap_penalty + out_lap_penalty)

    return float(np.median(losses)) if losses else 0.0
