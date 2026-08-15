import pytest
import json
import tempfile
from pathlib import Path
from src.circuit_profile import CircuitProfile
from src.extract_data import extract_circuit_profile, resolve_circuit_name, _lap_time_to_seconds


def test_lap_time_to_seconds_handles_nat_values():
    import numpy as np
    import pandas as pd
    assert np.isnan(_lap_time_to_seconds(np.timedelta64("NaT")))
    assert np.isnan(_lap_time_to_seconds(pd.NaT))
    assert _lap_time_to_seconds(np.timedelta64(1500, "ms")) == 1.5
    assert _lap_time_to_seconds(83.4) == 83.4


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

    # SOFT base_time should be reasonable (race pace, not unrealistic)
    assert profile.compounds["SOFT"].base_time < 100.0, f"SOFT base_time too large: {profile.compounds['SOFT'].base_time}"

    assert profile.pit_loss_seconds > 10
    assert profile.base_lap_time_seconds > 70
    assert profile.weather_matrix.dry_ratio > 0.9

    # r_squared should be saved for each compound (from pooled model)
    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert profile.compounds[c].r_squared != 0.0

    # Degradation should be NON-NEGATIVE with the pooled model
    # (fuel effect + track evolution separated from tire wear)
    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert profile.compounds[c].alpha >= 0.0, f"{c} alpha is {profile.compounds[c].alpha}"

    # New fields
    assert profile.fuel_effect_seconds_per_kg > 0
    assert profile.total_fuel_kg > 0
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
        assert loaded.compounds["SOFT"].base_time == profile.compounds["SOFT"].base_time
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
        diff = abs(profile_2024.compounds[c].alpha - profile_multi.compounds[c].alpha)
        assert diff < 0.05, f"{c} alpha unstable: diff={diff:.4f}"


@pytest.mark.slow
def test_multi_year_silverstone():
    """Multi-year extraction works for another circuit (Silverstone)."""
    profile = extract_circuit_profile("Silverstone", years=[2023, 2024])
    assert profile.circuit_name == "Silverstone"
    assert profile.total_laps > 40
    for c in ["SOFT", "MEDIUM", "HARD"]:
        assert c in profile.compounds
        assert profile.compounds[c].alpha >= 0.0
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


def test_main_prints_base_time_and_alpha(capsys, monkeypatch):
    """main.py prints the new exponential fields (base_time, alpha)."""
    import main as main_mod
    from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix

    def fake_extract(name, years):
        return CircuitProfile(
            circuit_name=name,
            total_laps=66,
            pit_loss_seconds=22.0,
            compounds={
                "SOFT": CompoundParams(base_time=81.5, alpha=0.001, max_laps=26),
                "MEDIUM": CompoundParams(base_time=81.65, alpha=0.001, max_laps=31),
                "HARD": CompoundParams(base_time=81.7, alpha=0.001, max_laps=37),
            },
            weather_matrix=WeatherMatrix(
                states=["dry", "wet"],
                transition_probs=[[0.99, 0.01], [0.1, 0.9]],
            ),
            base_lap_time_seconds=81.5,
        )

    monkeypatch.setattr(main_mod, "extract_circuit_profile", fake_extract)
    main_mod.main(argv=["Synthetic", "-o", "/tmp/main_test.json"])
    out = capsys.readouterr().out
    assert "base=81.500s" in out
    assert "alpha=0.0010" in out


def test_resolve_circuit_name_identity():
    """Known official name returns unchanged."""
    assert resolve_circuit_name("Spain") == "Spain"


def test_resolve_circuit_name_alias():
    """Known alias returns official name."""
    assert resolve_circuit_name("Spa") == "Belgium"
    assert resolve_circuit_name("Interlagos") == "Brazil"
    assert resolve_circuit_name("Francorchamps") == "Belgium"


def test_lift_weather_to_laps_assigns_dry_default_when_no_weather():
    import pandas as pd
    from src.extract_data import _lift_weather_to_laps

    laps = pd.DataFrame({
        "LapNumber": [1, 2, 3],
        "LapStartTime": pd.to_timedelta([0, 90, 180], unit="s"),
        "LapTime_seconds": [80.0, 81.0, 82.0],
    })
    out = _lift_weather_to_laps(laps, None)
    assert list(out["weather_state"]) == ["dry"] * 3


def test_lift_weather_to_laps_backward_align():
    import pandas as pd
    from src.extract_data import _lift_weather_to_laps

    laps = pd.DataFrame({
        "LapNumber": [1, 2, 3],
        "LapStartTime": pd.to_timedelta([0, 90, 180], unit="s"),
    })
    weather = pd.DataFrame({
        "Time": pd.to_timedelta([0, 100], unit="s"),
        "Rainfall": [False, True],
    })
    out = _lift_weather_to_laps(laps, weather)
    assert list(out["weather_state"]) == ["dry", "dry", "wet"]


def test_estimate_weather_pace_factors_from_data():
    import pandas as pd
    from src.extract_data import estimate_weather_pace_factors

    laps = pd.DataFrame({
        "Compound": ["SOFT"] * 12 + ["MEDIUM"] * 12,
        "weather_state": ["dry"] * 6 + ["wet"] * 6 + ["dry"] * 6 + ["wet"] * 6,
        "LapTime_seconds": [80.0] * 6 + [80.0 * 1.1] * 6 + [81.0] * 6 + [81.0 * 1.1] * 6,
    })
    fac = estimate_weather_pace_factors(laps)
    assert fac["dry"] == 1.0
    assert fac["wet"] == pytest.approx(1.1, abs=0.01)
    assert fac["intermediate"] == 1.03


def test_estimate_weather_pace_factors_falls_back_without_rain():
    import pandas as pd
    from src.extract_data import estimate_weather_pace_factors

    laps = pd.DataFrame({
        "Compound": ["SOFT"] * 6,
        "weather_state": ["dry"] * 6,
        "LapTime_seconds": [80.0] * 6,
    })
    fac = estimate_weather_pace_factors(laps)
    assert fac == {"dry": 1.0, "intermediate": 1.03, "wet": 1.06}
