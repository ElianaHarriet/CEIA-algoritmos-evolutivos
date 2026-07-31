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
