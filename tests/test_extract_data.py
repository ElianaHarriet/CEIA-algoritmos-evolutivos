import pytest
import json
import tempfile
from pathlib import Path
from src.circuit_profile import CircuitProfile
from src.extract_data import extract_circuit_profile


def test_extract_circuit_profile_structure():
    """Extract profile for Spain 2024 and validate structure."""
    profile = extract_circuit_profile(circuit_name="Spain", years=[2024])

    assert isinstance(profile, CircuitProfile)
    assert profile.circuit_name == "Spain"
    assert profile.total_laps > 50

    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert c in profile.compounds
        assert profile.compounds[c].max_laps > 10

    # MEDIUM and HARD should degrade faster than SOFT (fuel burn-off masks SOFT deg)
    assert profile.compounds["HARD"].degradation >= profile.compounds["SOFT"].degradation

    assert profile.pit_loss_seconds > 10
    assert profile.base_lap_time_seconds > 70
    assert profile.weather_matrix.dry_ratio > 0.9


def test_extract_circuit_profile_json_roundtrip():
    """Profile roundtrips through JSON file."""
    profile = extract_circuit_profile(circuit_name="Spain", years=[2024])

    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
        profile.save(f.name)
        tmp_path = f.name

    try:
        loaded = CircuitProfile.load(tmp_path)
        assert loaded.circuit_name == profile.circuit_name
        assert loaded.total_laps == profile.total_laps
        assert loaded.compounds["SOFT"].delta == profile.compounds["SOFT"].delta
    finally:
        Path(tmp_path).unlink()


@pytest.mark.slow
def test_multi_year_parameters_stable():
    """Degradation parameters are stable when pooling multiple years."""
    profile_2024 = extract_circuit_profile("Spain", years=[2024])
    profile_multi = extract_circuit_profile("Spain", years=[2023, 2024])

    for c in ["SOFT", "MEDIUM", "HARD"]:
        diff = abs(profile_2024.compounds[c].degradation - profile_multi.compounds[c].degradation)
        assert diff < 0.5, f"{c} degradation unstable: diff={diff:.4f}"
