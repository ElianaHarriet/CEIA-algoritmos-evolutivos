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


def test_compute_baselines_uses_reeval_seed(synthetic_profile):
    from src.run_comparison import compute_baselines, reevaluate, _baselines_for, REEVAL_SEED
    from src.strategy_utils import evaluate
    import numpy as np
    bl = compute_baselines(synthetic_profile, n_scenarios=30)
    baseline = _baselines_for(synthetic_profile)["even_2stop_HHM"]
    rng = np.random.default_rng(REEVAL_SEED)
    direct = evaluate(synthetic_profile, baseline, n_scenarios=30, rng=rng)
    assert abs(bl["even_2stop_HHM"] - direct) < 1e-9
    res = {"compounds": baseline.compounds, "pit_laps": baseline.pit_laps}
    reeval = reevaluate(dict(res), synthetic_profile, n_scenarios=30)["reeval_fitness"]
    assert abs(bl["even_2stop_HHM"] - reeval) < 1e-9


def test_load_profile_missing_file_raises_value_error(tmp_path):
    from src.run_comparison import load_profile
    import pytest
    with pytest.raises(ValueError):
        load_profile(tmp_path / "nope_profile.json")


def test_cli_rejects_invalid_int_args(monkeypatch):
    import sys
    from src import run_comparison
    monkeypatch.setattr(sys, "argv", ["prog", "--runs", "0"])
    try:
        run_comparison.main()
        raise AssertionError("expected SystemExit")
    except SystemExit as e:
        assert e.code != 0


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


def test_main_e2e(tmp_path, monkeypatch, synthetic_profile):
    import json
    import sys
    from src import run_comparison

    monkeypatch.setattr(run_comparison, "load_profile", lambda path: synthetic_profile)

    seen_params = []

    def fake_run_once(circuit, profile, algo, seed, ga_params, cem_params):
        seen_params.append((algo, dict(ga_params)))
        if algo == "ga":
            compounds, pit_laps, fitness = ["SOFT", "MEDIUM", "HARD"], [26, 57], 5200.0
        else:
            compounds, pit_laps, fitness = ["SOFT", "SOFT", "HARD"], [26, 52], 5150.0
        return {
            "circuit": circuit,
            "algo": algo,
            "seed": seed,
            "best_fitness": fitness,
            "n_stints": 3,
            "n_pits": 2,
            "compounds": compounds,
            "pit_laps": pit_laps,
            "n_evals": 500,
            "n_simulations": 5000,
            "history": [{"x": 0, "best": 5300.0, "mean": 5350.0}],
        }

    monkeypatch.setattr(run_comparison, "run_once", fake_run_once)

    out = tmp_path / "out.json"
    figs = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", [
        "prog", "--circuits", "Synthetic", "--runs", "3",
        "--budget-fair", "--baselines", "--reeval-scenarios", "5",
        "--output", str(out), "--plot-dir", str(figs),
    ])

    run_comparison.main()

    assert out.exists()
    payload = json.loads(out.read_text())
    assert len(payload["results"]) == 6
    assert payload["summary"]["Synthetic"]["ga"]["n"] == 3
    assert payload["summary"]["Synthetic"]["mannwhitneyu"]["p_value"] is not None
    assert payload["summary"]["Synthetic"]["mannwhitneyu"]["winner"] == "cem"
    assert "baselines" in payload and "Synthetic" in payload["baselines"]
    assert all("reeval_fitness" in r for r in payload["results"])
    ga_params = next(p for a, p in seen_params if a == "ga")
    assert ga_params["pop_size"] > run_comparison.GA_PARAMS["pop_size"]
    assert (figs / "boxplots_ga_vs_cem.png").exists()
    assert (figs / "optimal_strategy_synthetic_ga.png").exists()
    assert (figs / "optimal_strategy_synthetic_cem.png").exists()
