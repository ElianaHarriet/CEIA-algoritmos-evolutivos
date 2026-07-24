from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix


def test_validate_clean_profile():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds={
            "SOFT": CompoundParams(delta=0.0, degradation=0.08, max_laps=15, n_samples=30),
            "MEDIUM": CompoundParams(delta=0.2, degradation=0.05, max_laps=25, n_samples=40),
            "HARD": CompoundParams(delta=0.4, degradation=0.03, max_laps=35, n_samples=50),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.9, 0.1], [0.3, 0.7]],
            dry_ratio=0.8,
        ),
        base_lap_time_seconds=80.0,
    )
    assert profile.validate() == []


def test_validate_negative_pit_loss():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=-1.0,
        compounds={
            "SOFT": CompoundParams(delta=0.0, degradation=0.08, max_laps=15, n_samples=30),
            "MEDIUM": CompoundParams(delta=0.2, degradation=0.05, max_laps=25, n_samples=40),
            "HARD": CompoundParams(delta=0.4, degradation=0.03, max_laps=35, n_samples=50),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.9, 0.1], [0.3, 0.7]],
            dry_ratio=0.8,
        ),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("pit_loss_seconds=-1.0" in e for e in errors)


def test_validate_red_flag_pit_loss():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=2397.0,
        compounds={
            "SOFT": CompoundParams(delta=0.0, degradation=0.08, max_laps=15, n_samples=30),
            "MEDIUM": CompoundParams(delta=0.2, degradation=0.05, max_laps=25, n_samples=40),
            "HARD": CompoundParams(delta=0.4, degradation=0.03, max_laps=35, n_samples=50),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.9, 0.1], [0.3, 0.7]],
            dry_ratio=0.8,
        ),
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
            "SOFT": CompoundParams(delta=0.0, degradation=-0.1, max_laps=15, n_samples=30),
            "MEDIUM": CompoundParams(delta=0.2, degradation=0.05, max_laps=25, n_samples=40),
            "HARD": CompoundParams(delta=0.4, degradation=0.03, max_laps=35, n_samples=50),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.9, 0.1], [0.3, 0.7]],
            dry_ratio=0.8,
        ),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("SOFT.degradation=-0.1" in e for e in errors)


def test_validate_missing_compound():
    profile = CircuitProfile(
        circuit_name="test",
        total_laps=50,
        pit_loss_seconds=20.0,
        compounds={
            "SOFT": CompoundParams(delta=0.0, degradation=0.08, max_laps=15, n_samples=30),
            "HARD": CompoundParams(delta=0.4, degradation=0.03, max_laps=35, n_samples=50),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "wet"],
            transition_probs=[[0.9, 0.1], [0.3, 0.7]],
            dry_ratio=0.8,
        ),
        base_lap_time_seconds=80.0,
    )
    errors = profile.validate()
    assert any("missing compound MEDIUM" in e for e in errors)
