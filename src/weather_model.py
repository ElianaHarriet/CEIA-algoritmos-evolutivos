import numpy as np
import pandas as pd
from src.circuit_profile import WeatherMatrix


def _classify_rainfall(rainfall: bool) -> str:
    return "wet" if rainfall else "dry"


def build_weather_transition_matrix(weather_data: pd.DataFrame) -> WeatherMatrix:
    if "Rainfall" not in weather_data.columns:
        return WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.99, 0.01], [0.1, 0.9]],
            dry_ratio=0.95,
        )

    states = weather_data["Rainfall"].apply(_classify_rainfall)
    unique_states = ["dry", "wet"]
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
