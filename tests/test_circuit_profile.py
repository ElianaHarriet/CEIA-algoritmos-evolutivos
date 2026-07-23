import json
import tempfile
from pathlib import Path
from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix


def test_circuit_profile_roundtrip():
    """Profile serializes and deserializes to/from JSON without data loss."""
    profile = CircuitProfile(
        circuit_name="Spain",
        total_laps=66,
        pit_loss_seconds=21.5,
        compounds={
            "SOFT": CompoundParams(delta=0.0, degradation=0.12, max_laps=25),
            "MEDIUM": CompoundParams(delta=0.3, degradation=0.08, max_laps=35),
            "HARD": CompoundParams(delta=0.7, degradation=0.05, max_laps=50),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "wet", "intermediate"],
            transition_probs=[
                [0.9, 0.02, 0.08],
                [0.1, 0.8, 0.1],
                [0.2, 0.1, 0.7],
            ],
        ),
        base_lap_time_seconds=78.5,
    )
    as_dict = profile.to_dict()
    restored = CircuitProfile.from_dict(as_dict)
    assert restored.circuit_name == "Spain"
    assert restored.compounds["SOFT"].degradation == 0.12
    assert restored.weather_matrix.states == ["dry", "wet", "intermediate"]


def test_circuit_profile_save_load():
    """Profile roundtrips through actual JSON file."""
    profile = CircuitProfile(
        circuit_name="Monza",
        total_laps=53,
        pit_loss_seconds=22.0,
        compounds={
            "SOFT": CompoundParams(delta=0.0, degradation=0.15, max_laps=20),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.95, 0.05], [0.2, 0.8]],
        ),
        base_lap_time_seconds=80.0,
    )
    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
        profile.save(f.name)
        tmp_path = f.name
    try:
        loaded = CircuitProfile.load(tmp_path)
        assert loaded.circuit_name == "Monza"
        assert loaded.total_laps == 53
        assert abs(loaded.pit_loss_seconds - 22.0) < 0.01
    finally:
        Path(tmp_path).unlink()
