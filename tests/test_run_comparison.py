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


def test_baseline_labels_match_n_stops(synthetic_profile):
    from src.run_comparison import _baselines_for
    bl = _baselines_for(synthetic_profile)
    for label, strat in bl.items():
        n_stops = len(strat.pit_laps)
        # "even_Nstop_X" must reflect the number of pit stops, not the number
        # of compounds (a 2-compound strategy is a 1-stop strategy).
        assert label.split("_")[1] == f"{n_stops}stop", f"{label} has {n_stops} stops"
    assert "even_1stop_HM" in bl
    assert "even_2stop_HM" not in bl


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


def test_summarize_tie_has_no_winner():
    from src.run_comparison import summarize
    results = (
        [{"circuit": "Spain", "algo": "ga", "best_fitness": 5300.0, "seed": i} for i in range(30)]
        + [{"circuit": "Spain", "algo": "cem", "best_fitness": 5300.0, "seed": i} for i in range(30)]
    )
    mw = summarize(results)["Spain"]["mannwhitneyu"]
    wx = summarize(results)["Spain"]["wilcoxon"]
    assert mw["significant"] is False or mw["winner"] is None
    assert wx["winner"] is None or wx["significant"] is False


def test_summarize_wilcoxon_paired_and_effect_size():
    from src.run_comparison import summarize
    # Same seeds, CEM consistently slower is expressed as positive GA-CEM diffs;
    # here CEM is faster so diffs are negative and the winner is CEM.
    results = []
    for i in range(30):
        results.append({"circuit": "Spain", "algo": "ga", "reeval_fitness": 5200.0, "seed": i})
        results.append({"circuit": "Spain", "algo": "cem", "reeval_fitness": 5100.0, "seed": i})
    s = summarize(results, metric="reeval_fitness")
    wx = s["Spain"]["wilcoxon"]
    assert wx["significant"] is True
    assert wx["winner"] == "cem"
    assert wx["p_value"] < 0.05
    eff = s["Spain"]["effect_size"]
    assert eff["n_pairs"] == 30
    assert eff["mean_rel_diff"] == pytest.approx(100.0 / 5100.0, abs=1e-9)
    assert eff["median_rel_diff"] == pytest.approx(100.0 / 5100.0, abs=1e-9)


def test_dump_payload_replaces_inf_with_null(tmp_path):
    from src.run_comparison import dump_payload
    import json
    out = tmp_path / "p.json"
    dump_payload({"a": float("inf"), "b": {"c": float("-inf")}, "d": [1.0, float("nan")]}, out)
    raw = out.read_text()
    assert "Infinity" not in raw
    assert "NaN" not in raw
    data = json.loads(raw)
    assert data["a"] is None and data["b"]["c"] is None and data["d"][1] is None


def test_compute_baselines_omits_infinite(tmp_path, synthetic_profile):
    import numpy as np
    from src.run_comparison import compute_baselines
    bl = compute_baselines(synthetic_profile, n_scenarios=30)
    assert all(np.isfinite(v) for v in bl.values())


def test_run_once_reports_real_budget(synthetic_profile):
    from src.run_comparison import run_once, GA_PARAMS, QUICK_GA, CEM_PARAMS, QUICK_CEM
    ga = run_once("Synthetic", synthetic_profile, "ga", seed=1,
                  ga_params={**GA_PARAMS, **QUICK_GA}, cem_params={})
    cem = run_once("Synthetic", synthetic_profile, "cem", seed=1,
                   ga_params={}, cem_params={**CEM_PARAMS, **QUICK_CEM})
    assert ga["n_evals_total"] >= ga["n_evals"]
    assert cem["n_evals_total"] == cem["n_evals"]
    assert ga["n_simulations"] == ga["n_evals_total"] * QUICK_GA["n_scenarios"]
    assert cem["n_simulations"] == cem["n_evals_total"] * QUICK_CEM["n_scenarios"]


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


def test_main_n_jobs_propagated(tmp_path, monkeypatch, synthetic_profile):
    import json
    import sys
    from src import run_comparison

    monkeypatch.setattr(run_comparison, "load_profile", lambda path: synthetic_profile)
    captured = []

    def fake_run_once(circuit, profile, algo, seed, ga_params, cem_params):
        captured.append((algo, dict(ga_params), dict(cem_params)))
        if algo == "ga":
            compounds, pit_laps, fitness = ["SOFT", "HARD"], [26], 5200.0
        else:
            compounds, pit_laps, fitness = ["SOFT", "SOFT", "HARD"], [22, 44], 5150.0
        return {
            "circuit": circuit, "algo": algo, "seed": seed,
            "best_fitness": fitness, "n_stints": 2, "n_pits": 1,
            "compounds": compounds, "pit_laps": pit_laps,
            "n_evals": 50, "n_simulations": 100,
            "history": [{"x": 0, "best": 5300.0, "mean": 5350.0}],
        }

    monkeypatch.setattr(run_comparison, "run_once", fake_run_once)
    monkeypatch.setattr(sys, "argv", [
        "prog", "--circuits", "Synthetic", "--runs", "2", "--quick",
        "--n-jobs", "4", "--output", str(tmp_path / "out.json"),
        "--plot-dir", str(tmp_path / "figs"),
    ])
    run_comparison.main()
    assert len(captured) == 4
    for algo, gp, cp in captured:
        assert gp["n_jobs"] == 4
        assert cp["n_jobs"] == 4


def test_load_checkpoint_missing_or_corrupt(tmp_path):
    from src.run_comparison import _load_checkpoint
    assert _load_checkpoint(tmp_path / "nope.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert _load_checkpoint(bad) == {}


def test_merge_shards_dedupes_and_merges(tmp_path):
    import json
    from src.run_comparison import merge_shards
    s1 = tmp_path / "s1.json"
    s2 = tmp_path / "s2.json"
    out = tmp_path / "out.json"
    s1.write_text(json.dumps({"results": [
        {"circuit": "A", "algo": "ga", "seed": 42, "best_fitness": 100.0},
        {"circuit": "A", "algo": "ga", "seed": 43, "best_fitness": 110.0},
    ], "baselines": {"A": {"x": 1.0}}}))
    s2.write_text(json.dumps({"results": [
        {"circuit": "A", "algo": "ga", "seed": 43, "best_fitness": 110.0},
        {"circuit": "B", "algo": "cem", "seed": 42, "best_fitness": 120.0},
    ], "baselines": {"B": {"x": 2.0}}}))
    merge_shards([str(s1), str(s2)], out, plot_dir=None, profiles_dir="data/profiles")
    data = json.loads(out.read_text())
    assert len(data["results"]) == 3
    assert data["summary"]["A"]["ga"]["n"] == 2
    assert data["summary"]["B"]["cem"]["n"] == 1
    assert data["baselines"] == {"A": {"x": 1.0}, "B": {"x": 2.0}}


def test_main_resumes_from_checkpoint(tmp_path, monkeypatch, synthetic_profile):
    import json
    import sys
    from src import run_comparison

    monkeypatch.setattr(run_comparison, "load_profile", lambda path: synthetic_profile)
    calls = {"n": 0}

    def fake_run_once(circuit, profile, algo, seed, ga_params, cem_params):
        calls["n"] += 1
        fitness = 5200.0 if algo == "ga" else 5150.0
        return {
            "circuit": circuit, "algo": algo, "seed": seed,
            "best_fitness": fitness, "n_stints": 2, "n_pits": 1,
            "compounds": ["SOFT", "HARD"], "pit_laps": [26],
            "n_evals": 50, "n_simulations": 100,
            "history": [{"x": 0, "best": 5300.0, "mean": 5350.0}],
        }

    monkeypatch.setattr(run_comparison, "run_once", fake_run_once)
    out = tmp_path / "out.json"

    def run_cli():
        monkeypatch.setattr(sys, "argv", [
            "prog", "--circuits", "Synthetic", "--runs", "2", "--quick",
            "--output", str(out), "--plot-dir", "", "--baselines",
        ])
        run_comparison.main()

    run_cli()
    first_runs = calls["n"]
    assert first_runs == 4
    assert json.loads(out.read_text())["summary"]["Synthetic"]["ga"]["n"] == 2

    run_cli()
    assert calls["n"] == first_runs
    payload = json.loads(out.read_text())
    assert len(payload["results"]) == 4
    assert "Synthetic" in payload["baselines"]
