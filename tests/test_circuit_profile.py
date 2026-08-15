from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix


def _dry_compounds(base_lap=80.0):
    return {
        "SOFT": CompoundParams(base_time=base_lap, alpha=0.001, max_laps=15, n_samples=30),
        "MEDIUM": CompoundParams(base_time=base_lap + 0.2, alpha=0.0006, max_laps=25, n_samples=40),
        "HARD": CompoundParams(base_time=base_lap + 0.4, alpha=0.0004, max_laps=35, n_samples=50),
    }


def _weather_matrix():
    return WeatherMatrix(
        states=["dry", "wet"],
        transition_probs=[[0.9, 0.1], [0.3, 0.7]],
        dry_ratio=0.8,
    )


def test_validate_clean_profile():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds=_dry_compounds(),
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=80.0,
    )
    assert profile.validate() == []


def test_validate_negative_pit_loss():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=-1.0,
        compounds=_dry_compounds(),
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("pit_loss_seconds=-1.0" in e for e in errors)


def test_validate_red_flag_pit_loss():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=2397.0,
        compounds=_dry_compounds(),
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("red flag" in e for e in errors)


def test_validate_negative_degradation():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds={
            "SOFT": CompoundParams(base_time=80.0, alpha=-0.001, max_laps=15, n_samples=30),
            "MEDIUM": CompoundParams(base_time=80.2, alpha=0.0006, max_laps=25, n_samples=40),
            "HARD": CompoundParams(base_time=80.4, alpha=0.0004, max_laps=35, n_samples=50),
        },
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("SOFT.alpha=-0.001" in e for e in errors)


def test_validate_missing_compound():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds={
            "SOFT": CompoundParams(base_time=80.0, alpha=0.001, max_laps=15, n_samples=30),
            "HARD": CompoundParams(base_time=80.4, alpha=0.0004, max_laps=35, n_samples=50),
        },
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("missing compound MEDIUM" in e for e in errors)


def test_validate_track_evolution_out_of_range():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds=_dry_compounds(),
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=80.0,
        track_evolution_per_lap=-2.0,
    )
    errors = profile.validate()
    assert any("track_evolution_per_lap" in e for e in errors)


def test_validate_fuel_effect_out_of_range():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds=_dry_compounds(),
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=80.0,
        fuel_effect_seconds_per_kg=2.0,
    )
    errors = profile.validate()
    assert any("fuel_effect_seconds_per_kg" in e for e in errors)


def test_validate_invalid_weather_state():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds=_dry_compounds(),
        weather_matrix=WeatherMatrix(
            states=["sunny", "rainy"],
            transition_probs=[[0.9, 0.1], [0.3, 0.7]],
            dry_ratio=0.8,
        ),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("invalid state" in e for e in errors)


def test_validate_wet_compound_negative_degradation():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds=_dry_compounds(),
        wet_compounds={
            "INTERMEDIATE": CompoundParams(base_time=90.0, alpha=-0.0001, max_laps=30, n_samples=20),
        },
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("INTERMEDIATE.alpha=-0.0001" in e for e in errors)


def test_validate_rejects_non_positive_base_time():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=66,
        pit_loss_seconds=22.0,
        compounds={
            "SOFT": CompoundParams(base_time=0.0, alpha=0.001, max_laps=26, n_samples=30),
            "MEDIUM": CompoundParams(base_time=81.65, alpha=0.001, max_laps=31, n_samples=40),
            "HARD": CompoundParams(base_time=81.7, alpha=0.001, max_laps=37, n_samples=50),
        },
        weather_matrix=_weather_matrix(),
        base_lap_time_seconds=81.5,
    )
    errors = profile.validate()
    assert any("base_time" in e and "SOFT" in e for e in errors)


def test_from_dict_does_not_mutate_input():
    data = {"delta": 80.0, "degradation": 0.05, "max_laps": 30, "n_samples": 10}
    cp = CompoundParams.from_dict(data)
    assert cp.base_time == 80.0
    assert cp.alpha == 0.05
    assert "delta" in data and "degradation" in data


def test_weather_pace_factors_default_on_from_dict_backcompat():
    import json
    data = {
        "circuit_name": "OldProfile",
        "total_laps": 40,
        "pit_loss_seconds": 22.0,
        "compounds": {
            "SOFT": {"base_time": 80.0, "alpha": 0.001, "max_laps": 20, "n_samples": 30},
            "MEDIUM": {"base_time": 81.0, "alpha": 0.001, "max_laps": 25, "n_samples": 30},
            "HARD": {"base_time": 82.0, "alpha": 0.001, "max_laps": 30, "n_samples": 30},
        },
        "weather_matrix": {
            "states": ["dry", "intermediate", "wet"],
            "transition_probs": [[0.8, 0.19, 0.01], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]],
            "dry_ratio": 0.9,
        },
        "base_lap_time_seconds": 80.0,
        "wet_compounds": {},
    }
    profile = CircuitProfile.from_dict(data)
    assert profile.weather_pace_factors == {"dry": 1.0, "intermediate": 1.03, "wet": 1.06}
    assert profile.validate() == []


def test_weather_pace_factors_to_dict_and_validate():
    profile = CircuitProfile(
        circuit_name="Test",
        total_laps=40,
        pit_loss_seconds=22.0,
        compounds={
            "SOFT": CompoundParams(base_time=80.0, alpha=0.001, max_laps=20, n_samples=30),
            "MEDIUM": CompoundParams(base_time=81.0, alpha=0.001, max_laps=25, n_samples=30),
            "HARD": CompoundParams(base_time=82.0, alpha=0.001, max_laps=30, n_samples=30),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "intermediate", "wet"],
            transition_probs=[[0.8, 0.19, 0.01], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]],
            dry_ratio=0.9,
        ),
        base_lap_time_seconds=80.0,
        wet_compounds={},
        weather_pace_factors={"dry": 1.0, "intermediate": 1.05, "wet": 1.2},
    )
    assert profile.validate() == []
    d = profile.to_dict()
    assert d["weather_pace_factors"]["wet"] == 1.2
    assert CircuitProfile.from_dict(d).weather_pace_factors["wet"] == 1.2


def test_validate_weather_pace_factor_out_of_range():
    profile = CircuitProfile(
        circuit_name="Test",
        total_laps=40,
        pit_loss_seconds=22.0,
        compounds={
            "SOFT": CompoundParams(base_time=80.0, alpha=0.001, max_laps=20, n_samples=30),
            "MEDIUM": CompoundParams(base_time=81.0, alpha=0.001, max_laps=25, n_samples=30),
            "HARD": CompoundParams(base_time=82.0, alpha=0.001, max_laps=30, n_samples=30),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "intermediate", "wet"],
            transition_probs=[[0.8, 0.19, 0.01], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]],
            dry_ratio=0.9,
        ),
        base_lap_time_seconds=80.0,
        wet_compounds={},
        weather_pace_factors={"dry": 1.0, "intermediate": 2.0, "wet": 1.06},
    )
    errors = profile.validate()
    assert any("intermediate" in e and "out of range" in e for e in errors)
