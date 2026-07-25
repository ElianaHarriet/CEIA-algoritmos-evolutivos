import numpy as np
import pandas as pd
from src.circuit_profile import WeatherMatrix


def _classify_weather(row):
    rainfall = row.get("Rainfall", False)
    track_status = row.get("TrackStatus", None)

    if not rainfall:
        return "dry"

    if track_status is not None:
        status_str = str(track_status).strip()
        if status_str == "4":
            return "wet"
        else:
            return "intermediate"

    return "wet"


def build_weather_transition_matrix(weather_data: pd.DataFrame) -> WeatherMatrix:
    if len(weather_data) == 0 or "Rainfall" not in weather_data.columns:
        return WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.99, 0.01], [0.1, 0.9]],
            dry_ratio=0.95,
        )

    has_track_status = "TrackStatus" in weather_data.columns
    if has_track_status:
        unique_states = ["dry", "intermediate", "wet"]
    else:
        unique_states = ["dry", "wet"]

    states = weather_data.apply(_classify_weather, axis=1)
    n = len(unique_states)
    transition_counts = np.zeros((n, n), dtype=float)

    for i in range(len(states) - 1):
        s0 = unique_states.index(states.iloc[i])
        s1 = unique_states.index(states.iloc[i + 1])
        transition_counts[s0, s1] += 1

    transition_probs = []
    for i in range(n):
        row_sum = transition_counts[i].sum()
        if row_sum > 0:
            transition_probs.append((transition_counts[i] / row_sum).tolist())
        else:
            probs = [0.0] * n
            probs[i] = 1.0
            transition_probs.append(probs)

    dry_ratio = float((states == "dry").mean())
    return WeatherMatrix(
        states=unique_states,
        transition_probs=transition_probs,
        dry_ratio=dry_ratio,
    )
