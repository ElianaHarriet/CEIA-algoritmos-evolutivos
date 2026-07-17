import numpy as np
import pandas as pd


def extract_pit_loss(laps: pd.DataFrame) -> float:
    pit_laps = laps[laps["PitInTime"].notna()].copy()
    if len(pit_laps) == 0:
        return 0.0

    losses = []
    for _, pit_row in pit_laps.iterrows():
        driver = pit_row["Driver"]
        driver_laps = laps[laps["Driver"] == driver]
        non_pit = driver_laps[driver_laps["PitInTime"].isna()]
        if len(non_pit) < 3:
            continue
        baseline = non_pit["LapTime_seconds"].median()
        losses.append(pit_row["LapTime_seconds"] - baseline)

    return float(np.median(losses)) if losses else 0.0
