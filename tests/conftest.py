import os
from pathlib import Path

import pytest
import fastf1


def _fastf1_cache_available() -> bool:
    """True when the offline FastF1 HTTP/data cache is present."""
    candidates = [
        Path(os.environ.get("FASTF1_CACHE_DIR", "")),
        Path.home() / "Library" / "Caches" / "fastf1",
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fastf1",
    ]
    return any(d.is_dir() and any(d.iterdir()) for d in candidates if str(d))


@pytest.fixture(scope="session")
def spain_2024_profile():
    """Return pre-computed CircuitProfile for Spain 2024 (skips offline without cache)."""
    if not _fastf1_cache_available():
        pytest.skip("FastF1 cache not found; slow tests need offline data")
    from src.extract_data import extract_circuit_profile
    return extract_circuit_profile("Spain", years=[2024])


@pytest.fixture(scope="session")
def synthetic_profile():
    """FastF1-free CircuitProfile used by GA/CEM/plots tests."""
    from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix
    return CircuitProfile(
        circuit_name="Synthetic",
        total_laps=66,
        pit_loss_seconds=22.0,
        compounds={
            "SOFT": CompoundParams(base_time=81.5, alpha=0.09 / 81.5, max_laps=26),
            "MEDIUM": CompoundParams(base_time=81.65, alpha=0.08 / 81.65, max_laps=31),
            "HARD": CompoundParams(base_time=81.7, alpha=0.07 / 81.7, max_laps=37),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.99, 0.01], [0.1, 0.9]],
            dry_ratio=0.95,
        ),
        base_lap_time_seconds=81.5,
        fuel_effect_seconds_per_kg=0.03,
        total_fuel_kg=110.0,
        track_evolution_per_lap=-0.01,
        safety_car_probability=0.05,
    )
