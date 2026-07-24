import numpy as np
import pandas as pd

MAX_PIT_PENALTY = 120.0


def _is_red_flag_pit(pit_row, next_lap, driver_laps) -> bool:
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

    pit_time = pit_row.get("Time", pd.NaT)
    out_time = out_lap.get("Time", pd.NaT)
    if pd.notna(out_time) and pd.notna(pit_time):
        elapsed = (out_time - pit_time).total_seconds()
        if elapsed > MAX_PIT_PENALTY:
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


def extract_pit_loss(laps: pd.DataFrame) -> float:
    pit_laps = laps[laps["PitInTime"].notna()].copy()
    if len(pit_laps) == 0:
        return 0.0

    losses = []
    for _, pit_row in pit_laps.iterrows():
        driver = pit_row["Driver"]
        pit_lap_num = pit_row["LapNumber"]
        driver_laps = laps[laps["Driver"] == driver].sort_values("LapNumber")

        if pd.isna(pit_lap_num):
            continue

        non_pit = driver_laps[driver_laps["PitInTime"].isna()]
        if len(non_pit) < 3:
            continue
        baseline = non_pit["LapTime_seconds"].median()

        in_lap_penalty = pit_row["LapTime_seconds"] - baseline

        next_lap = driver_laps[driver_laps["LapNumber"] == pit_lap_num + 1]
        if len(next_lap) == 0:
            if in_lap_penalty <= MAX_PIT_PENALTY:
                losses.append(in_lap_penalty)
            continue

        if _is_red_flag_pit(pit_row, next_lap, driver_laps):
            continue

        out_lap_penalty = next_lap.iloc[0]["LapTime_seconds"] - baseline

        losses.append(in_lap_penalty + out_lap_penalty)

    return float(np.median(losses)) if losses else 0.0
