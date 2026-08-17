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


def test_build_weather_transitions_only_dry_wet():
    """FastF1 weather has no TrackStatus: only dry/wet states are produced.

    Rainfall is the only signal available, so any rainy sample maps to "wet"
    (there is no intermediate state recoverable from the data).
    """
    weather = pd.DataFrame({
        "Rainfall": [False, False, True, True, True, False],
        "TrackStatus": ["1", "1", "2", "4", "4", "1"],
    })
    result = build_weather_transition_matrix(weather)

    assert result.states == ["dry", "wet"]
    assert result.dry_ratio == 0.5

    dry_i, wet_i = 0, 1
    assert result.transition_probs[dry_i][dry_i] == 0.5
    assert result.transition_probs[dry_i][wet_i] == 0.5
    assert abs(result.transition_probs[wet_i][wet_i] - 2.0 / 3.0) < 1e-6
    assert abs(result.transition_probs[wet_i][dry_i] - 1.0 / 3.0) < 1e-6


def test_build_weather_dry_ratio_from_rainfall_only():
    weather = pd.DataFrame({
        "Rainfall": [False] * 80 + [True] * 20,
        "TrackStatus": ["1"] * 80 + ["4"] * 20,
    })
    result = build_weather_transition_matrix(weather)
    assert result.states == ["dry", "wet"]
    assert abs(result.dry_ratio - 0.8) < 0.01


def test_build_weather_empty_data_returns_defaults():
    """Empty weather data returns default dry matrix with dry_ratio=0.95."""
    weather = pd.DataFrame()
    result = build_weather_transition_matrix(weather)
    assert result.states == ["dry", "wet"]
    assert result.transition_probs[0][0] == 0.99
    assert result.dry_ratio == 0.95


def test_build_weather_fallback_2state():
    weather = pd.DataFrame({
        "Rainfall": [False, False, True, True, False],
    })
    result = build_weather_transition_matrix(weather)

    assert result.states == ["dry", "wet"]
    assert abs(sum(result.transition_probs[0]) - 1.0) < 1e-6
    assert abs(sum(result.transition_probs[1]) - 1.0) < 1e-6
