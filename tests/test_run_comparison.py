import math
import pytest
from src.run_comparison import load_profile, summarize, run_once


def test_load_profile_rejects_invalid(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{}")
    with pytest.raises(ValueError):
        load_profile(p)


def test_summarize_stats():
    results = [
        {"circuit": "Spain", "algo": "ga", "best_fitness": 100.0},
        {"circuit": "Spain", "algo": "ga", "best_fitness": 200.0},
        {"circuit": "Spain", "algo": "cem", "best_fitness": 150.0},
    ]
    s = summarize(results)
    assert s["Spain"]["ga"]["median"] == 150.0
    assert s["Spain"]["ga"]["min"] == 100.0
    assert s["Spain"]["ga"]["n"] == 2


def test_run_once_ga_small(synthetic_profile):
    from src.run_comparison import GA_PARAMS, QUICK_GA
    res = run_once("Spain", synthetic_profile, "ga", seed=1,
                   ga_params={**GA_PARAMS, **QUICK_GA}, cem_params={})
    assert math.isfinite(res["best_fitness"])
    assert len(res["compounds"]) == len(res["pit_laps"]) + 1


def test_match_ga_budget_scales_to_cem():
    from src.run_comparison import match_ga_budget, GA_PARAMS, CEM_PARAMS
    matched = match_ga_budget(GA_PARAMS, CEM_PARAMS)
    target = CEM_PARAMS["pop_size"] * CEM_PARAMS["max_iterations"] * CEM_PARAMS["max_pits"]
    got = matched["pop_size"] * matched["max_generations"]
    assert abs(got - target) / target < 0.1
    assert matched["pop_size"] > GA_PARAMS["pop_size"]


def test_reevaluate_uses_fixed_seed(synthetic_profile):
    from src.run_comparison import reevaluate
    res = {"compounds": ["SOFT", "HARD"], "pit_laps": [33]}
    r1 = reevaluate(dict(res), synthetic_profile, n_scenarios=50)
    r2 = reevaluate(dict(res), synthetic_profile, n_scenarios=50)
    assert r1["reeval_fitness"] == r2["reeval_fitness"]


def test_summarize_supports_metric_and_significance():
    from src.run_comparison import summarize
    results = []
    for v in [5300.0 + i for i in range(6)]:
        results.append({"circuit": "Spain", "algo": "ga", "best_fitness": v, "reeval_fitness": v})
    for v in [5200.0 + i for i in range(6)]:
        results.append({"circuit": "Spain", "algo": "cem", "best_fitness": v, "reeval_fitness": v})
    s = summarize(results, metric="reeval_fitness")
    assert s["Spain"]["ga"]["median"] == 5302.5
    assert "mannwhitneyu" in s["Spain"]
    assert s["Spain"]["mannwhitneyu"]["p_value"] is not None


def test_summarize_significance_detects_winner():
    from src.run_comparison import summarize
    results = (
        [{"circuit": "Spain", "algo": "ga", "best_fitness": 5300.0 + i} for i in range(30)]
        + [{"circuit": "Spain", "algo": "cem", "best_fitness": 5200.0 + i} for i in range(30)]
    )
    s = summarize(results)
    mw = s["Spain"]["mannwhitneyu"]
    assert mw["winner"] == "cem"
    assert mw["significant"] is True


def test_summarize_skips_significance_for_small_samples():
    from src.run_comparison import summarize
    results = [
        {"circuit": "Spain", "algo": "ga", "best_fitness": 100.0},
        {"circuit": "Spain", "algo": "ga", "best_fitness": 200.0},
        {"circuit": "Spain", "algo": "cem", "best_fitness": 150.0},
    ]
    s = summarize(results)
    assert s["Spain"]["mannwhitneyu"]["p_value"] is None
