import math
import numpy as np
import pytest
from src.cem import CEMParams, sample_strategy, _init_distributions, _select_elite_indices, _update_distributions, run_cem
from src.strategy_utils import is_valid, make_strategy


def test_sample_strategy_shape(synthetic_profile):
    rng = np.random.default_rng(1)
    compound_dist, pit_dist = _init_distributions(synthetic_profile, k=2, rng=rng)
    s = sample_strategy(synthetic_profile, compound_dist, pit_dist, rng)
    assert len(s.compounds) == len(s.pit_laps) + 1
    assert s.n_pits == 2


def test_sample_strategy_deterministic(synthetic_profile):
    rng1 = np.random.default_rng(2)
    compound_dist, pit_dist = _init_distributions(synthetic_profile, k=2, rng=rng1)
    s1 = sample_strategy(synthetic_profile, compound_dist, pit_dist, rng1)
    rng2 = np.random.default_rng(2)
    cd2, pd2 = _init_distributions(synthetic_profile, k=2, rng=rng2)
    s2 = sample_strategy(synthetic_profile, cd2, pd2, rng2)
    assert s1.compounds == s2.compounds and s1.pit_laps == s2.pit_laps


def test_sample_strategy_pit_count_matches(synthetic_profile):
    """Every sample has exactly k pits regardless of duplicate-sampled laps."""
    rng = np.random.default_rng(8)
    compound_dist, pit_dist = _init_distributions(synthetic_profile, k=3, rng=rng)
    for _ in range(200):
        s = sample_strategy(synthetic_profile, compound_dist, pit_dist, rng)
        assert s.n_pits == 3
        assert len(s.compounds) == len(s.pit_laps) + 1


def test_init_targets_even_splits(synthetic_profile):
    rng = np.random.default_rng(3)
    _, pit_dist = _init_distributions(synthetic_profile, k=2, rng=rng)
    assert len(pit_dist) == 2
    assert abs(pit_dist[0].sum() - 1.0) < 1e-9
    assert int(np.argmax(pit_dist[0])) + 1 == synthetic_profile.total_laps // 3


def test_select_elite_picks_best_finite(synthetic_profile):
    fitnesses = [math.inf, 10.0, 5.0, math.inf, 1.0]
    idx = _select_elite_indices(fitnesses, elite_size=2)
    assert idx == [4, 2]


def test_update_distributions_shifts_toward_elites(synthetic_profile):
    rng = np.random.default_rng(4)
    cd, pd = _init_distributions(synthetic_profile, k=2, rng=rng)
    elites = [make_strategy(synthetic_profile, ["SOFT", "MEDIUM", "HARD"], [22, 44])
              for _ in range(10)]
    _update_distributions(synthetic_profile, cd, pd, elites, learning_rate=1.0)
    assert cd[0].argmax() == 0
    assert abs(cd[0].sum() - 1.0) < 1e-9
    assert abs(pd[0].sum() - 1.0) < 1e-9


def test_run_cem_small(synthetic_profile):
    params = CEMParams(pop_size=30, max_iterations=5, elite_ratio=0.2,
                       learning_rate=0.7, max_pits=2, n_scenarios=5)
    result = run_cem(synthetic_profile, params, np.random.default_rng(42))
    assert math.isfinite(result.best_fitness)
    assert is_valid(synthetic_profile, result.best_strategy)
    assert 1 <= result.n_pits_used <= 2


def test_run_cem_deterministic(synthetic_profile):
    params = CEMParams(pop_size=30, max_iterations=5, n_scenarios=5, max_pits=2)
    a = run_cem(synthetic_profile, params, np.random.default_rng(7))
    b = run_cem(synthetic_profile, params, np.random.default_rng(7))
    assert a.best_fitness == b.best_fitness


def test_cem_fallback_strategy_valid(synthetic_profile):
    from src.strategy_utils import fallback_strategy, is_valid
    for k in [2, 3]:
        assert is_valid(synthetic_profile, fallback_strategy(synthetic_profile, n_pits=k))


def test_run_cem_reports_eval_count(synthetic_profile):
    params = CEMParams(pop_size=10, max_iterations=3, n_scenarios=5, max_pits=2)
    result = run_cem(synthetic_profile, params, np.random.default_rng(1))
    assert result.n_evals > 0
    budget = params.pop_size * params.max_iterations * params.max_pits
    assert budget <= result.n_evals <= budget + params.max_pits


def test_cem_beats_naive_baseline(synthetic_profile):
    from src.strategy_utils import evaluate, make_strategy
    baseline = evaluate(
        synthetic_profile,
        make_strategy(synthetic_profile, ["SOFT", "MEDIUM", "HARD"], [22, 44]),
        n_scenarios=5, rng=np.random.default_rng(42),
    )
    params = CEMParams(pop_size=40, max_iterations=6, n_scenarios=5, max_pits=3)
    result = run_cem(synthetic_profile, params, np.random.default_rng(42))
    assert math.isfinite(result.best_fitness)
    assert result.best_fitness < baseline


def test_run_cem_max_pits_zero_raises(synthetic_profile):
    params = CEMParams(pop_size=5, max_iterations=2, n_scenarios=5, max_pits=0)
    with pytest.raises(ValueError):
        run_cem(synthetic_profile, params, np.random.default_rng(0))


def test_run_cem_all_inf_falls_back(synthetic_profile):
    """When no finite fitness exists, CEM returns a valid fallback, not inf."""
    params = CEMParams(pop_size=1, max_iterations=1, n_scenarios=5, max_pits=2)
    result = run_cem(synthetic_profile, params, np.random.default_rng(1))
    assert math.isfinite(result.best_fitness)
    assert is_valid(synthetic_profile, result.best_strategy)


def test_run_cem_raises_when_no_fallback_possible():
    """CEM raises a controlled ValueError when no valid fallback strategy exists."""
    from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix
    profile = CircuitProfile(
        circuit_name="Single",
        total_laps=66,
        pit_loss_seconds=22.0,
        compounds={"SOFT": CompoundParams(base_time=81.5, alpha=0.001, max_laps=40)},
        weather_matrix=WeatherMatrix(states=["dry"], transition_probs=[[1.0]]),
        base_lap_time_seconds=81.5,
    )
    params = CEMParams(pop_size=5, max_iterations=2, n_scenarios=5, max_pits=2)
    with pytest.raises(ValueError):
        run_cem(profile, params, np.random.default_rng(0))


def test_run_cem_short_race_does_not_crash():
    from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix
    profile = CircuitProfile(
        circuit_name="Sprint",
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
    params = CEMParams(pop_size=10, max_iterations=3, n_scenarios=5, max_pits=3)
    result = run_cem(profile, params, np.random.default_rng(0))
    assert math.isfinite(result.best_fitness)
    assert is_valid(profile, result.best_strategy)
    assert result.n_pits_used <= profile.total_laps - 1


def test_cem_integration_real_profile():
    from src.circuit_profile import CircuitProfile
    profile = CircuitProfile.load("data/profiles/spain_profile.json")
    params = CEMParams(pop_size=20, max_iterations=4, n_scenarios=5, max_pits=3)
    result = run_cem(profile, params, np.random.default_rng(42))
    assert math.isfinite(result.best_fitness)
    assert is_valid(profile, result.best_strategy)
