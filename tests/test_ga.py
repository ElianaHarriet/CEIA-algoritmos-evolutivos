import math
import numpy as np
import pytest
from src.ga import GAParams, random_strategy, mutate, crossover, run_ga, tournament_select
from src.strategy_utils import is_valid


def test_random_strategy_valid(synthetic_profile):
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert is_valid(synthetic_profile, random_strategy(synthetic_profile, rng, max_pits=3))


def test_random_strategy_deterministic_seed(synthetic_profile):
    a = random_strategy(synthetic_profile, np.random.default_rng(7), max_pits=3)
    b = random_strategy(synthetic_profile, np.random.default_rng(7), max_pits=3)
    assert a.compounds == b.compounds and a.pit_laps == b.pit_laps


def test_mutate_returns_valid(synthetic_profile):
    rng = np.random.default_rng(4)
    for _ in range(100):
        s = random_strategy(synthetic_profile, rng, max_pits=3)
        assert is_valid(synthetic_profile, mutate(synthetic_profile, s, rng, max_pits=3))


def test_mutate_can_change_strategy(synthetic_profile):
    rng = np.random.default_rng(5)
    changed = False
    for _ in range(50):
        s = random_strategy(synthetic_profile, rng, max_pits=3)
        m = mutate(synthetic_profile, s, rng, max_pits=3)
        if (m.compounds, m.pit_laps) != (s.compounds, s.pit_laps):
            changed = True
            break
    assert changed


def test_mutate_add_pit_collision_does_not_crash(synthetic_profile):
    rng = np.random.default_rng(1234)
    for _ in range(500):
        s = random_strategy(synthetic_profile, rng, max_pits=3)
        m = mutate(synthetic_profile, s, rng, max_pits=3)
        assert is_valid(synthetic_profile, m)


def test_crossover_children_valid_and_consistent(synthetic_profile):
    rng = np.random.default_rng(3)
    p1 = random_strategy(synthetic_profile, np.random.default_rng(1), max_pits=3)
    p2 = random_strategy(synthetic_profile, np.random.default_rng(2), max_pits=3)
    for _ in range(50):
        c1, c2 = crossover(synthetic_profile, p1, p2, rng)
        for c in (c1, c2):
            assert len(c.compounds) == len(c.pit_laps) + 1
            assert is_valid(synthetic_profile, c)


def test_tournament_select_picks_global_best(synthetic_profile):
    fitnesses = [10.0, 5.0, 1.0, 8.0, 3.0]
    assert tournament_select(fitnesses, len(fitnesses), np.random.default_rng(6)) == 2


def test_tournament_select_ignores_inf_when_finite_exist():
    fitnesses = [math.inf, 5.0, math.inf, 8.0, 3.0]
    best = tournament_select(fitnesses, 3, np.random.default_rng(0))
    assert fitnesses[best] < math.inf


def test_tournament_select_all_inf_returns_some_index():
    fitnesses = [math.inf, math.inf, math.inf]
    assert tournament_select(fitnesses, 2, np.random.default_rng(0)) in [0, 1, 2]


def test_run_ga_small(synthetic_profile):
    params = GAParams(pop_size=12, max_generations=4, n_scenarios=5,
                      tournament_size=3, elitism_count=2, mut_rate=0.3, cx_rate=0.8)
    result = run_ga(synthetic_profile, params, np.random.default_rng(42))
    assert math.isfinite(result.best_fitness)
    assert is_valid(synthetic_profile, result.best_strategy)
    assert len(result.history) == params.max_generations
    bests = [h.best_fitness for h in result.history]
    assert bests == sorted(bests, reverse=True)


def test_run_ga_deterministic(synthetic_profile):
    params = GAParams(pop_size=12, max_generations=4, n_scenarios=5)
    a = run_ga(synthetic_profile, params, np.random.default_rng(99))
    b = run_ga(synthetic_profile, params, np.random.default_rng(99))
    assert a.best_fitness == b.best_fitness


def test_random_strategy_uses_varied_compounds(synthetic_profile):
    rng = np.random.default_rng(0)
    sequences = set()
    for _ in range(200):
        s = random_strategy(synthetic_profile, rng, max_pits=3)
        sequences.add(tuple(s.compounds))
    assert len(sequences) > 3


def test_random_strategy_small_race_does_not_crash():
    from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix
    profile = CircuitProfile(
        circuit_name="Tiny",
        total_laps=3,
        pit_loss_seconds=15.0,
        compounds={
            "SOFT": CompoundParams(base_time=80.0, alpha=0.001, max_laps=2),
            "MEDIUM": CompoundParams(base_time=80.2, alpha=0.001, max_laps=2),
            "HARD": CompoundParams(base_time=80.4, alpha=0.001, max_laps=2),
        },
        weather_matrix=WeatherMatrix(states=["dry"], transition_probs=[[1.0]]),
        base_lap_time_seconds=80.0,
    )
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = random_strategy(profile, rng, max_pits=3)
        assert is_valid(profile, s)


def test_fallback_strategy_valid_on_small_race():
    from src.strategy_utils import fallback_strategy
    from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix
    profile = CircuitProfile(
        circuit_name="Tiny",
        total_laps=2,
        pit_loss_seconds=15.0,
        compounds={
            "SOFT": CompoundParams(base_time=80.0, alpha=0.001, max_laps=2),
            "MEDIUM": CompoundParams(base_time=80.2, alpha=0.001, max_laps=2),
            "HARD": CompoundParams(base_time=80.4, alpha=0.001, max_laps=2),
        },
        weather_matrix=WeatherMatrix(states=["dry"], transition_probs=[[1.0]]),
        base_lap_time_seconds=80.0,
    )
    s = fallback_strategy(profile)
    assert is_valid(profile, s)


def test_run_ga_max_pits_zero_raises(synthetic_profile):
    params = GAParams(pop_size=5, max_generations=2, n_scenarios=5, max_pits=0)
    with pytest.raises(ValueError):
        run_ga(synthetic_profile, params, np.random.default_rng(0))


def test_random_strategy_max_pits_zero_uses_fallback(synthetic_profile):
    s = random_strategy(synthetic_profile, np.random.default_rng(0), max_pits=0)
    assert is_valid(synthetic_profile, s)

def test_run_ga_reports_eval_count(synthetic_profile):
    params = GAParams(pop_size=8, max_generations=3, n_scenarios=5)
    result = run_ga(synthetic_profile, params, np.random.default_rng(1))
    assert result.n_evals > 0
    assert result.n_evals <= params.pop_size * params.max_generations


def test_ga_beats_naive_baseline(synthetic_profile):
    from src.strategy_utils import evaluate, make_strategy
    baseline = evaluate(
        synthetic_profile,
        make_strategy(synthetic_profile, ["SOFT", "MEDIUM", "HARD"], [22, 44]),
        n_scenarios=5, rng=np.random.default_rng(42),
    )
    params = GAParams(pop_size=24, max_generations=8, n_scenarios=5, max_pits=3)
    result = run_ga(synthetic_profile, params, np.random.default_rng(42))
    assert math.isfinite(result.best_fitness)
    assert result.best_fitness < baseline


def test_ga_integration_real_profile():
    from src.circuit_profile import CircuitProfile
    profile = CircuitProfile.load("data/profiles/spain_profile.json")
    params = GAParams(pop_size=12, max_generations=3, n_scenarios=5, max_pits=3)
    result = run_ga(profile, params, np.random.default_rng(42))
    assert math.isfinite(result.best_fitness)
    assert is_valid(profile, result.best_strategy)


def test_fallback_strategy_raises_on_single_compound_profile():
    from src.strategy_utils import fallback_strategy
    from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix
    profile = CircuitProfile(
        circuit_name="Single",
        total_laps=66,
        pit_loss_seconds=22.0,
        compounds={"SOFT": CompoundParams(base_time=81.5, alpha=0.001, max_laps=40)},
        weather_matrix=WeatherMatrix(states=["dry"], transition_probs=[[1.0]]),
        base_lap_time_seconds=81.5,
    )
    with pytest.raises(ValueError):
        fallback_strategy(profile)
