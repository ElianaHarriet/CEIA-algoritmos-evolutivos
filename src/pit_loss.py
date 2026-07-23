import numpy as np
import pandas as pd


def extract_pit_loss(laps: pd.DataFrame) -> float:
    pit_laps = laps[laps["PitInTime"].notna()].copy()
    if len(pit_laps) == 0:
        return 0.0

    losses = []
    for _, pit_row in pit_laps.iterrows():
        driver = pit_row["Driver"]
        pit_lap_num = pit_row["LapNumber"]
        driver_laps = laps[laps["Driver"] == driver].sort_values("LapNumber")

        non_pit = driver_laps[driver_laps["PitInTime"].isna()]
        if len(non_pit) < 3:
            continue
        baseline = non_pit["LapTime_seconds"].median()

        in_lap_penalty = pit_row["LapTime_seconds"] - baseline

        next_lap = driver_laps[driver_laps["LapNumber"] == pit_lap_num + 1]
        if len(next_lap) == 0:
            losses.append(in_lap_penalty)
            continue
        out_lap_penalty = next_lap.iloc[0]["LapTime_seconds"] - baseline

        losses.append(in_lap_penalty + out_lap_penalty)

    return float(np.median(losses)) if losses else 0.0
