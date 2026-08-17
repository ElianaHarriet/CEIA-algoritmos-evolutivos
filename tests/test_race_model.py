import pytest
import numpy as np
import math
from src.race_model import (
    PitStrategy,
    sample_weather_sequence,
    sample_sc_events,
    simulate_race,
    validate_strategy,
    compute_fitness,
    _stationary_distribution,
    _initial_weather_distribution,
    RaceResult,
    LapRecord,
)
from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix


def test_pit_strategy_creation():
    strategy = PitStrategy(
        compounds=["SOFT", "MEDIUM", "HARD"],
        pit_laps=[18, 42],
        initial_fuel_kg=110.0,
    )
    assert strategy.n_stints == 3
    assert strategy.n_pits == 2
    assert strategy.compounds == ["SOFT", "MEDIUM", "HARD"]
    assert strategy.pit_laps == [18, 42]


def test_pit_strategy_wrong_compound_count():
    with pytest.raises(ValueError, match="compounds must have"):
        PitStrategy(compounds=["SOFT"], pit_laps=[18, 42])


def test_pit_strategy_non_increasing_pit_laps():
    with pytest.raises(ValueError, match="strictly increasing"):
        PitStrategy(compounds=["SOFT", "MEDIUM", "HARD"], pit_laps=[42, 18])


def test_sample_sc_events_zero_prob():
    rng = np.random.default_rng(42)
    weather = ["dry"] * 66
    events = sample_sc_events(66, 0.0, weather, rng)
    assert events == []


def test_sample_sc_events_respects_min_lap():
    rng = np.random.default_rng(42)
    weather = ["dry"] * 66
    events = sample_sc_events(66, 1.0, weather, rng, min_lap=30)
    for start_lap, _ in events:
        assert start_lap >= 30


def test_sample_sc_events_no_overlap():
    rng = np.random.default_rng(42)
    weather = ["dry"] * 66
    events = sample_sc_events(66, 0.5, weather, rng)
    for i in range(len(events) - 1):
        end_current = events[i][0] + events[i][1]
        assert end_current <= events[i + 1][0]


def test_sample_sc_events_duration_range():
    rng = np.random.default_rng(42)
    weather = ["dry"] * 100
    events = sample_sc_events(100, 0.5, weather, rng)
    for _, duration in events:
        assert 2 <= duration <= 4


def test_sample_sc_events_deterministic_seed():
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    weather = ["dry"] * 66
    e1 = sample_sc_events(66, 0.1, weather, rng1)
    e2 = sample_sc_events(66, 0.1, weather, rng2)
    assert e1 == e2


def test_sample_weather_sequence_2state():
    matrix = WeatherMatrix(
        states=["dry", "wet"],
        transition_probs=[[0.99, 0.01], [0.1, 0.9]],
        dry_ratio=0.95,
    )
    rng = np.random.default_rng(42)
    seq = sample_weather_sequence(matrix, 66, rng)
    assert len(seq) == 66
    for state in seq:
        assert state in ["dry", "wet"]


def test_stationary_distribution_converges():
    trans = [[0.9, 0.1], [0.3, 0.7]]
    pi = _stationary_distribution(trans, n_steps=200)
    assert len(pi) == 2
    assert abs(sum(pi) - 1.0) < 1e-6
    assert all(p >= 0 for p in pi)


def test_initial_weather_distribution_uses_dry_ratio():
    matrix = WeatherMatrix(
        states=["dry", "wet"],
        transition_probs=[[1.0, 0.0], [0.0, 1.0]],
        dry_ratio=1.0,
    )
    init = _initial_weather_distribution(matrix)
    assert init[0] == 1.0 and init[1] == 0.0


def test_initial_weather_distribution_degenerate_matrix():
    matrix = WeatherMatrix(
        states=["dry", "wet"],
        transition_probs=[[1.0, 0.0], [0.0, 1.0]],
        dry_ratio=0.8,
    )
    init = _initial_weather_distribution(matrix)
    assert abs(sum(init) - 1.0) < 1e-9
    assert abs(init[0] - 0.8) < 1e-9


def test_sample_weather_sequence_starts_dry_with_dry_ratio_one():
    matrix = WeatherMatrix(
        states=["dry", "wet"],
        transition_probs=[[1.0, 0.0], [0.0, 1.0]],
        dry_ratio=1.0,
    )
    rng = np.random.default_rng(0)
    for _ in range(50):
        seq = sample_weather_sequence(matrix, 66, rng)
        assert seq[0] == "dry"
        assert all(s == "dry" for s in seq)


def test_sample_weather_sequence_3state():
    matrix = WeatherMatrix(
        states=["dry", "intermediate", "wet"],
        transition_probs=[
            [0.85, 0.10, 0.05],
            [0.10, 0.70, 0.20],
            [0.05, 0.15, 0.80],
        ],
        dry_ratio=0.8,
    )
    rng = np.random.default_rng(42)
    seq = sample_weather_sequence(matrix, 66, rng)
    assert len(seq) == 66
    for state in seq:
        assert state in ["dry", "intermediate", "wet"]


@pytest.fixture
def spain_profile():
    return CircuitProfile(
        circuit_name="Spain",
        total_laps=66,
        pit_loss_seconds=22.0,
        compounds={
            "SOFT": CompoundParams(base_time=81.5, alpha=0.09/81.5, max_laps=26),
            "MEDIUM": CompoundParams(base_time=81.65, alpha=0.08/81.65, max_laps=31),
            "HARD": CompoundParams(base_time=81.7, alpha=0.07/81.7, max_laps=37),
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


def test_simulate_race_single_stint(spain_profile):
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    weather = ["dry"] * 66
    rng = np.random.default_rng(42)

    result = simulate_race(spain_profile, strategy, weather)
    assert isinstance(result, RaceResult)
    assert len(result.laps) == 66
    assert result.n_pits == 0

    for rec in result.laps:
        assert rec.compound == "SOFT"
        assert rec.tyre_life == rec.lap_number
        assert not rec.is_pit_lap
        assert not rec.under_sc


def test_simulate_race_first_lap_time(spain_profile):
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    weather = ["dry"] * 66

    result = simulate_race(spain_profile, strategy, weather)
    lap1 = result.laps[0]

    cpd = spain_profile.compounds["SOFT"]
    expected = (
        cpd.base_time * math.exp(cpd.alpha * 1)
        + spain_profile.track_evolution_per_lap * 0
        + spain_profile.fuel_effect_seconds_per_kg * 110.0
    )
    assert abs(lap1.lap_time - expected) < 1e-4


def test_simulate_race_two_stints(spain_profile):
    strategy = PitStrategy(compounds=["SOFT", "MEDIUM"], pit_laps=[30], initial_fuel_kg=110.0)
    weather = ["dry"] * 66
    rng = np.random.default_rng(42)

    result = simulate_race(spain_profile, strategy, weather)
    assert result.n_pits == 1

    for i, rec in enumerate(result.laps):
        lap = i + 1
        if lap <= 30:
            assert rec.compound == "SOFT", f"Lap {lap}"
        else:
            assert rec.compound == "MEDIUM", f"Lap {lap}"

    pit_lap = result.laps[29]
    assert pit_lap.is_pit_lap
    assert pit_lap.compound == "SOFT"

    post_pit = result.laps[30]
    assert post_pit.compound == "MEDIUM"
    assert post_pit.tyre_life == 1


def test_simulate_race_with_sc(spain_profile):
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    weather = ["dry"] * 66
    rng = np.random.default_rng(42)
    sc_events = [(15, 3)]

    with_sc = simulate_race(spain_profile, strategy, weather, sc_events=sc_events)
    rng2 = np.random.default_rng(42)
    without_sc = simulate_race(spain_profile, strategy, weather)

    for i in range(66):
        w = with_sc.laps[i]
        wo = without_sc.laps[i]
        if 15 <= i + 1 < 18:
            assert w.under_sc, f"Lap {i+1} should be under SC"
            assert abs(w.lap_time - wo.lap_time - 5.0) < 0.01
        else:
            assert not w.under_sc, f"Lap {i+1} should not be under SC"
            assert w.lap_time == wo.lap_time


def test_simulate_race_pit_adds_loss(spain_profile):
    strategy = PitStrategy(compounds=["SOFT", "HARD"], pit_laps=[33], initial_fuel_kg=110.0)
    weather = ["dry"] * 66
    rng = np.random.default_rng(42)

    no_pit = simulate_race(spain_profile, PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0), weather)
    rng2 = np.random.default_rng(42)
    with_pit = simulate_race(spain_profile, strategy, weather)

    assert with_pit.laps[32].is_pit_lap
    pit_lap_time = with_pit.laps[32].lap_time
    same_compound_lap = no_pit.laps[32].lap_time
    assert pit_lap_time > same_compound_lap


def test_validate_strategy_valid(spain_profile):
    strategy = PitStrategy(
        compounds=["SOFT", "MEDIUM", "HARD"],
        pit_laps=[25, 55],
        initial_fuel_kg=110.0,
    )
    assert validate_strategy(spain_profile, strategy) == []


def test_validate_strategy_too_few_compounds(spain_profile):
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    errors = validate_strategy(spain_profile, strategy)
    assert any("at least 2" in e for e in errors)


def test_validate_strategy_exceeds_max_laps(spain_profile):
    strategy = PitStrategy(compounds=["SOFT", "HARD"], pit_laps=[40], initial_fuel_kg=110.0)
    errors = validate_strategy(spain_profile, strategy)
    assert any("max_laps" in e for e in errors)


def test_validate_strategy_pit_lap_on_last_lap(spain_profile):
    pit_last = PitStrategy(compounds=["SOFT", "HARD"], pit_laps=[66], initial_fuel_kg=110.0)
    errors = validate_strategy(spain_profile, pit_last)
    assert any("pit_lap 66 >= total_laps 66" in e for e in errors)


def test_validate_strategy_fuel_out_of_range(spain_profile):
    strategy = PitStrategy(compounds=["SOFT", "MEDIUM"], pit_laps=[33], initial_fuel_kg=200.0)
    errors = validate_strategy(spain_profile, strategy)
    assert any("out of range" in e for e in errors)


def test_validate_strategy_unknown_compound(spain_profile):
    strategy = PitStrategy(compounds=["SOFT", "WET"], pit_laps=[33], initial_fuel_kg=110.0)
    errors = validate_strategy(spain_profile, strategy)
    assert any("unknown" in e for e in errors)


def test_compute_fitness_valid_strategy(spain_profile):
    strategy = PitStrategy(
        compounds=["SOFT", "MEDIUM", "HARD"],
        pit_laps=[25, 55],
        initial_fuel_kg=110.0,
    )
    rng = np.random.default_rng(42)
    fitness = compute_fitness(spain_profile, strategy, rng, n_scenarios=10)
    assert math.isfinite(fitness)
    assert fitness > 0


def test_compute_fitness_invalid_strategy(spain_profile):
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    rng = np.random.default_rng(42)
    fitness = compute_fitness(spain_profile, strategy, rng, n_scenarios=10)
    assert fitness == math.inf


def test_compute_fitness_deterministic(spain_profile):
    strategy = PitStrategy(
        compounds=["SOFT", "MEDIUM", "HARD"],
        pit_laps=[25, 55],
        initial_fuel_kg=110.0,
    )
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    f1 = compute_fitness(spain_profile, strategy, rng1, n_scenarios=5)
    f2 = compute_fitness(spain_profile, strategy, rng2, n_scenarios=5)
    assert f1 == f2


def test_compute_fitness_n_scenarios_zero(spain_profile):
    strategy = PitStrategy(
        compounds=["SOFT", "MEDIUM", "HARD"],
        pit_laps=[25, 55],
        initial_fuel_kg=110.0,
    )
    rng = np.random.default_rng(42)
    fitness = compute_fitness(spain_profile, strategy, rng, n_scenarios=0)
    assert fitness == math.inf


def test_compute_fitness_more_scenarios_stable(spain_profile):
    strategy = PitStrategy(
        compounds=["SOFT", "MEDIUM", "HARD"],
        pit_laps=[25, 55],
        initial_fuel_kg=110.0,
    )
    rng = np.random.default_rng(42)
    fitness = compute_fitness(spain_profile, strategy, rng, n_scenarios=20)
    assert math.isfinite(fitness)
    assert 81.0 * 66 < fitness < 86.0 * 66


def test_integration_with_real_profile():
    profile = CircuitProfile.load("data/profiles/spain_profile.json")
    strategy = PitStrategy(compounds=["SOFT", "MEDIUM", "HARD"], pit_laps=[25, 50], initial_fuel_kg=110.0)

    rng = np.random.default_rng(42)
    fitness = compute_fitness(profile, strategy, rng, n_scenarios=50)

    assert math.isfinite(fitness)
    min_base = min(c.base_time for c in profile.compounds.values())
    max_base = max(c.base_time for c in profile.compounds.values())
    lower = min_base * profile.total_laps
    upper = (max_base + profile.pit_loss_seconds) * profile.total_laps
    assert lower < fitness < upper


def test_simulate_race_deterministic(spain_profile):
    strategy = PitStrategy(compounds=["SOFT", "MEDIUM", "HARD"], pit_laps=[20, 45], initial_fuel_kg=110.0)
    weather = ["dry"] * 66

    r1 = simulate_race(spain_profile, strategy, weather)
    r2 = simulate_race(spain_profile, strategy, weather)

    assert r1.total_time == r2.total_time
    for l1, l2 in zip(r1.laps, r2.laps):
        assert l1.lap_time == l2.lap_time


@pytest.fixture
def wet_profile():
    return CircuitProfile(
        circuit_name="WetTest",
        total_laps=40,
        pit_loss_seconds=22.0,
        compounds={
            "SOFT": CompoundParams(base_time=80.0, alpha=0.09/80.0, max_laps=20),
            "MEDIUM": CompoundParams(base_time=80.15, alpha=0.08/80.15, max_laps=25),
            "HARD": CompoundParams(base_time=80.20, alpha=0.07/80.20, max_laps=30),
        },
        wet_compounds={
            "INTERMEDIATE": CompoundParams(base_time=95.0, alpha=0.03/95.0, max_laps=40, n_samples=50),
            "WET": CompoundParams(base_time=110.0, alpha=0.02/110.0, max_laps=40, n_samples=20),
        },
        weather_matrix=WeatherMatrix(
            states=["dry", "intermediate", "wet"],
            transition_probs=[[0.8, 0.15, 0.05], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]],
            dry_ratio=0.7,
        ),
        base_lap_time_seconds=80.0,
        fuel_effect_seconds_per_kg=0.03,
        total_fuel_kg=110.0,
        track_evolution_per_lap=0.0,
        safety_car_probability=0.05,
    )


def test_weather_target_compound_prefers_exact_wet(wet_profile):
    from src.race_model import _weather_target_compound
    assert _weather_target_compound("wet", "SOFT", wet_profile.wet_compounds) == "WET"
    assert _weather_target_compound("intermediate", "SOFT", wet_profile.wet_compounds) == "INTERMEDIATE"


def test_weather_target_compound_falls_back_intermediate_when_wet_absent(wet_profile):
    from src.race_model import _weather_target_compound
    wet_compounds = {
        "INTERMEDIATE": wet_profile.wet_compounds["INTERMEDIATE"],
        "WET": CompoundParams(base_time=110.0, alpha=0.02 / 110.0, max_laps=40, n_samples=0),
    }
    assert _weather_target_compound("wet", "SOFT", wet_compounds) == "INTERMEDIATE"


def test_weather_target_compound_dry_no_weather_switch(wet_profile):
    from src.race_model import _weather_target_compound
    assert _weather_target_compound("dry", "SOFT", wet_profile.wet_compounds) == "SOFT"


def test_weather_pit_not_triggered_on_lap_one(wet_profile):
    weather = ["wet"] * 40
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather)
    assert result.n_pits == 1, "Pits once (lap 2), never on the opening lap"


def test_dry_compound_slowed_by_rain_pace_factor(wet_profile):
    weather = ["dry"] * 10 + ["wet"] * 30
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather, auto_weather_pits=False)
    soft = wet_profile.compounds["SOFT"]
    lap11 = result.laps[10]
    base = soft.base_time * math.exp(soft.alpha * 11)
    fuel = wet_profile.fuel_effect_seconds_per_kg * (110.0 - 27.5)
    expected = base * wet_profile.weather_pace_factors["wet"] + fuel
    assert lap11.lap_time == pytest.approx(expected, rel=1e-6)


def test_dry_lap_not_adjusted_by_rain_pace_factor(wet_profile):
    weather = ["dry"] * 40
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather, auto_weather_pits=False)
    soft = wet_profile.compounds["SOFT"]
    lap11 = result.laps[10]
    base = soft.base_time * math.exp(soft.alpha * 11)
    fuel = wet_profile.fuel_effect_seconds_per_kg * (110.0 - 27.5)
    expected = base + fuel
    assert lap11.lap_time == pytest.approx(expected, rel=1e-6)


def test_wet_compound_weather_pit_switches_compound(wet_profile):
    weather = ["dry"] * 10 + ["wet"] * 10 + ["dry"] * 20
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather)

    assert result.n_pits == 2, f"Expected 2 weather pits, got {result.n_pits}"

    for i, rec in enumerate(result.laps):
        lap = i + 1
        if lap <= 10:
            assert rec.compound == "SOFT", f"Lap {lap}: expected SOFT, got {rec.compound}"
        elif lap <= 11:
            assert rec.is_pit_lap, f"Lap {lap}: expected pit lap"
            assert rec.compound == "SOFT", f"Lap {lap}: pit on SOFT"
            assert rec.lap_time > wet_profile.compounds["SOFT"].base_time + wet_profile.pit_loss_seconds - 1, "pit lap should include pit loss"
        elif lap <= 20:
            assert rec.compound == "WET", f"Lap {lap}: expected WET, got {rec.compound}"
        elif lap <= 21:
            # Return-to-dry pit: lap 21 still races on WET but is a pit lap (the
            # dry compound is mounted at the end of the lap, in effect for lap 22).
            assert rec.is_pit_lap, f"Lap {lap}: expected pit lap returning to dry"
            assert rec.compound == "WET", f"Lap {lap}: pit lap should still be on WET before the switch"
        else:
            assert rec.compound == "SOFT", f"Lap {lap}: expected SOFT, got {rec.compound}"


def test_wet_compound_lap_time_uses_wet_delta(wet_profile):
    weather = ["dry"] * 5 + ["wet"] * 35
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather)

    lap7 = result.laps[6]
    assert lap7.compound == "WET"
    assert lap7.tyre_life == 1
    fuel = wet_profile.fuel_effect_seconds_per_kg * (110.0 - 6 * wet_profile.total_fuel_kg / 40)
    expected = 110.0 * math.exp(0.02 / 110.0) + fuel
    assert lap7.lap_time == pytest.approx(expected, abs=0.001)


def test_wet_compound_auto_pits_false(wet_profile):
    weather = ["dry"] * 10 + ["wet"] * 30
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather, auto_weather_pits=False)

    assert result.n_pits == 0
    for rec in result.laps:
        assert rec.compound == "SOFT"


def test_rain_never_faster_than_dry(wet_profile):
    # The pace factor for rain must always slow the car down. A full-design race
    # run every lap on the same dry compound must be slower under weather than dry.
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    dry = simulate_race(wet_profile, strategy, ["dry"] * 40, auto_weather_pits=False)
    wet = simulate_race(wet_profile, strategy, ["wet"] * 40, auto_weather_pits=False)
    inter = simulate_race(wet_profile, strategy, ["intermediate"] * 40, auto_weather_pits=False)

    assert wet.total_time > dry.total_time
    assert inter.total_time > dry.total_time
    assert wet.total_time > inter.total_time


def test_weather_pace_factors_monotone(wet_profile):
    f = wet_profile.weather_pace_factors
    assert f["dry"] <= f["intermediate"] <= f["wet"]


def test_wet_compound_intermediate_switch(wet_profile):
    weather = ["dry"] * 10 + ["intermediate"] * 5 + ["dry"] * 25
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather)

    assert result.n_pits == 2
    lap11 = result.laps[10]
    assert lap11.compound == "SOFT"
    assert lap11.is_pit_lap

    lap12 = result.laps[11]
    assert lap12.compound == "INTERMEDIATE"


def test_wet_compound_no_wet_data_in_profile(spain_profile):
    weather = ["dry"] * 30 + ["wet"] * 36
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(spain_profile, strategy, weather)

    assert result.n_pits == 0

    for rec in result.laps:
        assert rec.compound == "SOFT"


def test_wet_compound_interaction_with_planned_pit(wet_profile):
    weather = ["dry"] * 15 + ["wet"] * 10 + ["dry"] * 15
    strategy = PitStrategy(compounds=["SOFT", "HARD"], pit_laps=[20], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather)

    pit_laps = [i + 1 for i, rec in enumerate(result.laps) if rec.is_pit_lap]
    assert 16 in pit_laps, "Weather pit at lap 16 (first wet lap)"
    assert 26 in pit_laps, "Weather pit at lap 26 (back to dry)"
    assert 20 in pit_laps, "Planned pit at lap 20"

    lap16 = result.laps[15]
    assert lap16.compound == "SOFT"
    assert lap16.is_pit_lap

    lap17 = result.laps[16]
    assert lap17.compound == "WET", f"Lap 17: expected WET, got {lap17.compound}"

    lap20 = result.laps[19]
    assert lap20.is_pit_lap
    assert result.laps[20].compound == "WET", "Planned pit during wet: weather compound wins"


def test_validate_strategy_accepts_wet_compound_in_strategy(wet_profile):
    strategy = PitStrategy(compounds=["SOFT", "MEDIUM", "INTERMEDIATE"], pit_laps=[20, 30], initial_fuel_kg=110.0)
    errors = validate_strategy(wet_profile, strategy)
    assert not errors


def test_wet_compound_tyre_life_resets_after_weather_pit(wet_profile):
    weather = ["dry"] * 10 + ["wet"] * 30
    strategy = PitStrategy(compounds=["SOFT"], pit_laps=[], initial_fuel_kg=110.0)
    result = simulate_race(wet_profile, strategy, weather)

    assert result.laps[10].tyre_life == 11
    assert result.laps[11].tyre_life == 1, f"Lap 12: expected tyre_life=1, got {result.laps[11].tyre_life}"


def test_compute_fitness_with_wet_compounds(wet_profile):
    strategy = PitStrategy(compounds=["SOFT", "HARD"], pit_laps=[20], initial_fuel_kg=110.0)
    rng = np.random.default_rng(42)
    fitness = compute_fitness(wet_profile, strategy, rng, n_scenarios=10)
    assert fitness > 0
    assert fitness < 6000


@pytest.mark.slow
def test_integration_multi_circuit_simulate(spain_2024_profile):
    strategy = PitStrategy(compounds=["SOFT", "MEDIUM", "HARD"], pit_laps=[25, 50], initial_fuel_kg=110.0)
    weather = ["dry"] * spain_2024_profile.total_laps
    result = simulate_race(spain_2024_profile, strategy, weather)

    assert len(result.laps) == spain_2024_profile.total_laps
    assert result.n_pits == 2
    assert result.total_time > 0
    assert result.final_fuel_kg >= -1e-6, f"final_fuel negative: {result.final_fuel_kg}"

    for rec in result.laps:
        assert rec.lap_time > 0
        assert rec.fuel_before_lap >= -1e-6


@pytest.mark.slow
def test_integration_real_profile_multi_year_simulation(spain_2024_profile):
    strategy = PitStrategy(compounds=["SOFT", "MEDIUM", "HARD"], pit_laps=[20, 45], initial_fuel_kg=110.0)
    rng = np.random.default_rng(42)
    fitness = compute_fitness(spain_2024_profile, strategy, rng, n_scenarios=5)

    assert fitness > 0
    min_base = min(c.base_time for c in spain_2024_profile.compounds.values())
    max_base = max(c.base_time for c in spain_2024_profile.compounds.values())
    lower = min_base * spain_2024_profile.total_laps
    upper = (max_base + spain_2024_profile.pit_loss_seconds) * spain_2024_profile.total_laps
    assert lower < fitness < upper


@pytest.mark.slow
def test_integration_real_profile_with_weather_variability(spain_2024_profile):
    strategy = PitStrategy(compounds=["SOFT", "HARD"], pit_laps=[33], initial_fuel_kg=110.0)
    rng1 = np.random.default_rng(1)
    rng2 = np.random.default_rng(2)

    f1 = compute_fitness(spain_2024_profile, strategy, rng1, n_scenarios=5)
    f2 = compute_fitness(spain_2024_profile, strategy, rng2, n_scenarios=5)

    assert f1 > 0
    assert f2 > 0


@pytest.mark.slow
def test_compute_fitness_parallel_matches_sequential(spain_profile):
    strategy = PitStrategy(compounds=["SOFT", "MEDIUM", "HARD"], pit_laps=[25, 55], initial_fuel_kg=110.0)
    rng1 = np.random.default_rng(42)
    seq = compute_fitness(spain_profile, strategy, rng1, n_scenarios=20, n_jobs=1)
    rng2 = np.random.default_rng(42)
    par = compute_fitness(spain_profile, strategy, rng2, n_scenarios=20, n_jobs=2)
    assert seq == par


def test_integration_real_profile_wet_compounds():
    from src.extract_data import extract_circuit_profile
    profile = extract_circuit_profile("Britain", years=[2024])
    has_wet = any(v.n_samples > 0 for v in profile.wet_compounds.values())

    if has_wet:
        strategy = PitStrategy(compounds=["SOFT", "MEDIUM"], pit_laps=[30], initial_fuel_kg=110.0)
        rng = np.random.default_rng(42)
        fitness = compute_fitness(profile, strategy, rng, n_scenarios=5)
        assert fitness > 0
    else:
        pytest.skip("No wet compound data available for Britain 2024")
