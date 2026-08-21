from src.plots import plot_convergence, plot_boxplots, plot_convergence_comparison, plot_optimal_strategy, plot_lap_times, COMPOUND_COLORS, _results_metric
from src.strategy_utils import make_strategy


def test_compound_colors_are_distinct_and_visible():
    assert len(set(COMPOUND_COLORS.values())) == len(COMPOUND_COLORS)
    assert COMPOUND_COLORS["HARD"] != "#ffffff"
    assert COMPOUND_COLORS["HARD"] != "white"


def test_results_metric_prefers_reeval_when_present():
    with_reeval = [{"best_fitness": 1.0, "reeval_fitness": 2.0}]
    without_reeval = [{"best_fitness": 1.0}]
    empty = []
    assert _results_metric(with_reeval) == "reeval_fitness"
    assert _results_metric(without_reeval) == "best_fitness"
    assert _results_metric(empty) == "best_fitness"


def test_plot_boxplots_writes_file_with_reeval_metric(tmp_path):
    results = [
        {"circuit": "Spain", "algo": "ga", "best_fitness": 5400.0, "reeval_fitness": 5200.0},
        {"circuit": "Spain", "algo": "cem", "best_fitness": 5450.0, "reeval_fitness": 5190.0},
    ]
    out = tmp_path / "box.png"
    plot_boxplots(results, out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_convergence_writes_file(tmp_path):
    history = [{"x": i, "best": 5400 - i, "mean": 5500 - i} for i in range(5)]
    out = tmp_path / "conv.png"
    plot_convergence(history, out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_convergence_comparison_writes_file(tmp_path):
    hist_ga = [{"x": i, "best": 5400 - i, "mean": 5500 - i} for i in range(5)]
    hist_cem = [{"x": i, "best": 5390 - i, "mean": 5500 - i} for i in range(5)]
    out = tmp_path / "both.png"
    plot_convergence_comparison(hist_ga, hist_cem, out, "Spain")
    assert out.exists() and out.stat().st_size > 0


def test_plot_boxplots_writes_file(tmp_path):
    results = [
        {"circuit": "Spain", "algo": "ga", "best_fitness": 5400.0},
        {"circuit": "Spain", "algo": "cem", "best_fitness": 5450.0},
    ]
    out = tmp_path / "box.png"
    plot_boxplots(results, out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_optimal_strategy_and_lap_times(tmp_path, synthetic_profile):
    s = make_strategy(synthetic_profile, ["SOFT", "HARD"], [33])
    out = tmp_path / "strat.png"
    plot_optimal_strategy(synthetic_profile, s, out)
    out2 = tmp_path / "laps.png"
    plot_lap_times(synthetic_profile, s, out2)
    assert out.exists() and out2.exists()


def test_plot_results_generates_both_algos(tmp_path, synthetic_profile):
    from src.plots import plot_results
    payload = {
        "results": [
            {"circuit": "Synthetic", "algo": "ga", "best_fitness": 5300.0,
             "compounds": ["SOFT", "HARD"], "pit_laps": [33],
             "history": [{"x": 0, "best": 5400.0, "mean": 5500.0}]},
            {"circuit": "Synthetic", "algo": "cem", "best_fitness": 5280.0,
             "compounds": ["HARD", "SOFT"], "pit_laps": [34],
             "history": [{"x": 0, "best": 5290.0, "mean": 5310.0}]},
        ],
    }
    profiles = {"Synthetic": synthetic_profile}
    plot_results(payload, profiles, str(tmp_path))
    for name in ["boxplots_ga_vs_cem.png",
                 "convergence_synthetic_ga.png", "convergence_synthetic_cem.png",
                 "optimal_strategy_synthetic_ga.png", "optimal_strategy_synthetic_cem.png",
                 "lap_times_synthetic_ga.png", "lap_times_synthetic_cem.png"]:
        assert (tmp_path / name).exists(), name


def test_plot_results_selects_reeval_best(monkeypatch, tmp_path, synthetic_profile):
    from src.plots import plot_results
    captured = {}

    def fake_plot_optimal(profile, strategy, path, algo=None):
        captured[(strategy.compounds[0], strategy.pit_laps[0])] = algo

    monkeypatch.setattr("src.plots.plot_optimal_strategy", fake_plot_optimal)
    payload = {
        "results": [
            {"circuit": "Synthetic", "algo": "ga", "best_fitness": 5195.0, "reeval_fitness": 5200.0,
             "compounds": ["SOFT", "HARD"], "pit_laps": [33],
             "history": [{"x": 0, "best": 5195.0, "mean": 5200.0}]},
            {"circuit": "Synthetic", "algo": "ga", "best_fitness": 5196.0, "reeval_fitness": 5190.0,
             "compounds": ["SOFT", "MEDIUM"], "pit_laps": [21],
             "history": [{"x": 0, "best": 5196.0, "mean": 5200.0}]},
        ],
    }
    profiles = {"Synthetic": synthetic_profile}
    plot_results(payload, profiles, str(tmp_path))
    assert captured == {("SOFT", 21): "ga"}
