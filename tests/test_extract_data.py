import pytest
import json
import tempfile
from pathlib import Path
from src.circuit_profile import CircuitProfile
from src.extract_data import extract_circuit_profile, resolve_circuit_name


@pytest.mark.slow
def test_extract_circuit_profile_structure():
    """Extract profile for Spain 2024 and validate structure."""
    profile = extract_circuit_profile(circuit_name="Spain", years=[2024])

    assert isinstance(profile, CircuitProfile)
    assert profile.circuit_name == "Spain"
    assert profile.total_laps > 50

    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert c in profile.compounds
        assert profile.compounds[c].max_laps > 10

    # SOFT delta should be small (base compound, fresh lap median - fastest lap)
    # Race pace is typically 3-7s slower than absolute fastest lap
    assert profile.compounds["SOFT"].delta < 10.0, f"SOFT delta too large: {profile.compounds['SOFT'].delta}"

    assert profile.pit_loss_seconds > 10
    assert profile.base_lap_time_seconds > 70
    assert profile.weather_matrix.dry_ratio > 0.9

    # r_squared should be saved for each compound (from pooled model)
    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert profile.compounds[c].r_squared != 0.0

    # Degradation should be NON-NEGATIVE with the pooled model
    # (fuel effect + track evolution separated from tire wear)
    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert profile.compounds[c].degradation >= 0.0, f"{c} degradation is {profile.compounds[c].degradation}"

    # New fields
    assert profile.fuel_effect_seconds_per_kg > 0
    assert profile.fuel_consumption_kg > 0
    assert profile.track_evolution_per_lap <= 0  # track gets faster
    assert profile.safety_car_probability > 0
    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert profile.compounds[c].n_samples > 0


@pytest.mark.slow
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
        assert loaded.safety_car_probability == profile.safety_car_probability
        assert loaded.compounds["SOFT"].n_samples == profile.compounds["SOFT"].n_samples
    finally:
        Path(tmp_path).unlink()


@pytest.mark.slow
def test_multi_year_parameters_stable():
    """Degradation parameters are stable when pooling multiple years."""
    profile_2024 = extract_circuit_profile("Spain", years=[2024])
    profile_multi = extract_circuit_profile("Spain", years=[2023, 2024])

    for c in ["SOFT", "MEDIUM", "HARD"]:
        diff = abs(profile_2024.compounds[c].degradation - profile_multi.compounds[c].degradation)
        assert diff < 0.05, f"{c} degradation unstable: diff={diff:.4f}"


@pytest.mark.slow
def test_multi_year_silverstone():
    """Multi-year extraction works for another circuit (Silverstone)."""
    profile = extract_circuit_profile("Silverstone", years=[2023, 2024])
    assert profile.circuit_name == "Silverstone"
    assert profile.total_laps > 40
    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert c in profile.compounds
        assert profile.compounds[c].degradation >= 0.0
        assert profile.compounds[c].n_samples > 0
    errors = profile.validate()
    assert len(errors) == 0, errors


@pytest.mark.slow
def test_multi_year_sample_count_increases():
    """Multi-year extraction should increase n_samples vs single year."""
    profile_single = extract_circuit_profile("Spain", years=[2024])
    profile_multi = extract_circuit_profile("Spain", years=[2023, 2024])
    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert profile_multi.compounds[c].n_samples >= profile_single.compounds[c].n_samples, (
            f"{c}: multi={profile_multi.compounds[c].n_samples} < single={profile_single.compounds[c].n_samples}"
        )


def test_resolve_circuit_name_identity():
    """Known official name returns unchanged."""
    assert resolve_circuit_name("Spain") == "Spain"


def test_resolve_circuit_name_alias():
    """Known alias returns official name."""
    assert resolve_circuit_name("Spa") == "Belgium"
    assert resolve_circuit_name("Interlagos") == "Brazil"
    assert resolve_circuit_name("Francorchamps") == "Belgium"
