import numpy as np
import pandas as pd
from src.circuit_profile import WeatherMatrix


def classify_weather(row) -> str:
    """Classify a weather sample as dry / intermediate / wet.

    FastF1 weather data carries only a boolean `Rainfall` per sample (no
    TrackStatus column), so a binary dry/wet split is the honest mapping:
    any rainfall -> "wet", none -> "dry". The intermediate/lap-specific
    nuance (rain intensity, status flags) is not recoverable from the data
    and is out of scope of the weather transition model.

    A previously used branch mapped TrackStatus "4" to "wet"; that is
    misleading on two counts: FastF1's weather frame has no TrackStatus,
    and in the lap frames code "4" means Safety Car, not standing water.
    """
    rainfall = row.get("Rainfall", False)
    return "wet" if rainfall else "dry"


def build_weather_transition_matrix(weather_data: pd.DataFrame) -> WeatherMatrix:
    if len(weather_data) == 0 or "Rainfall" not in weather_data.columns:
        return WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.99, 0.01], [0.1, 0.9]],
            dry_ratio=0.95,
        )

    states = weather_data.apply(classify_weather, axis=1)
    n = 2
    transition_counts = np.zeros((n, n), dtype=float)
    state_index = {"dry": 0, "wet": 1}

    for i in range(len(states) - 1):
        s0 = state_index[states.iloc[i]]
        s1 = state_index[states.iloc[i + 1]]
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
        states=["dry", "wet"],
        transition_probs=transition_probs,
        dry_ratio=dry_ratio,
    )
