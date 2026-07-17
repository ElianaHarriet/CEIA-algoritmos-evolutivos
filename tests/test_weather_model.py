import pandas as pd
import numpy as np
from src.weather_model import build_weather_transition_matrix


def test_build_weather_transition_matrix_dry():
    """100% dry race produces dry->dry prob of 1.0 and dry_ratio of 1.0."""
    weather = pd.DataFrame({
        "Rainfall": [False, False, False, False, False],
    })
    result = build_weather_transition_matrix(weather)
    assert set(result.states) == {"dry", "wet"}
    assert result.transition_probs[0][0] == 1.0  # dry->dry
    assert result.dry_ratio == 1.0


def test_build_weather_transition_matrix_wet():
    """100% wet race produces wet->wet prob of 1.0 and dry_ratio of 0.0."""
    weather = pd.DataFrame({
        "Rainfall": [True, True, True],
    })
    result = build_weather_transition_matrix(weather)
    assert result.transition_probs[1][1] == 1.0  # wet->wet
    assert result.dry_ratio == 0.0


def test_build_weather_transition_matrix_transitions():
    """Counts dry->wet and wet->dry transitions correctly."""
    weather = pd.DataFrame({
        "Rainfall": [False, False, True, True, False],
    })
    result = build_weather_transition_matrix(weather)
    assert result.transition_probs[0][1] > 0  # some dry->wet
    assert result.transition_probs[1][0] > 0  # some wet->dry
    assert abs(sum(result.transition_probs[0]) - 1.0) < 1e-6
    assert abs(sum(result.transition_probs[1]) - 1.0) < 1e-6
