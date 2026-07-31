import argparse
import json
from pathlib import Path

import numpy as np

from src.circuit_profile import CircuitProfile
from src.ga import GAParams, run_ga
from src.cem import CEMParams, run_cem
from src.plots import plot_results


GA_PARAMS = dict(pop_size=60, max_generations=30, mut_rate=0.2, cx_rate=0.8,
                 tournament_size=3, elitism_count=2, n_scenarios=15, max_pits=3, n_jobs=1)
CEM_PARAMS = dict(pop_size=200, max_iterations=30, elite_ratio=0.1,
                  learning_rate=0.7, max_pits=3, n_scenarios=15, n_jobs=1)
QUICK_GA = dict(pop_size=20, max_generations=5, n_scenarios=5)
QUICK_CEM = dict(pop_size=40, max_iterations=5, n_scenarios=5)


def load_profile(path: Path) -> CircuitProfile:
    try:
        profile = CircuitProfile.load(str(path))
    except (KeyError, json.JSONDecodeError) as e:
        raise ValueError(f"{path}: could not load profile: {e}") from e
    errors = profile.validate()
    if errors:
        raise ValueError(f"{path}: invalid profile: {errors}")
    return profile


def run_once(circuit_name, profile, algo, seed, ga_params, cem_params):
    rng = np.random.default_rng(seed)
    if algo == "ga":
        result = run_ga(profile, GAParams(**ga_params), rng)
    else:
        result = run_cem(profile, CEMParams(**cem_params), rng)
    return {
        "circuit": circuit_name,
        "algo": algo,
        "seed": seed,
        "best_fitness": result.best_fitness,
        "n_stints": result.best_strategy.n_stints,
        "n_pits": result.best_strategy.n_pits,
        "compounds": result.best_strategy.compounds,
        "pit_laps": result.best_strategy.pit_laps,
        "history": [
            {"x": r.generation if hasattr(r, "generation") else r.iteration,
             "best": r.best_fitness, "mean": r.mean_fitness}
            for r in result.history
        ],
    }


def summarize(results):
    out = {}
    for circuit in sorted({r["circuit"] for r in results}):
        out[circuit] = {}
        for algo in ["ga", "cem"]:
            vals = sorted(r["best_fitness"] for r in results
                          if r["circuit"] == circuit and r["algo"] == algo)
            if vals:
                out[circuit][algo] = {
                    "min": vals[0],
                    "q1": float(np.percentile(vals, 25)),
                    "median": float(np.median(vals)),
                    "q3": float(np.percentile(vals, 75)),
                    "max": vals[-1],
                    "mean": float(np.mean(vals)),
                    "n": len(vals),
                }
    return out


def main():
    parser = argparse.ArgumentParser(description="Run GA vs CEM comparison across circuits")
    parser.add_argument("--circuits", nargs="+", default=["Spain", "Monza"])
    parser.add_argument("--profiles-dir", default=".tmp")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="tiny params for smoke testing")
    parser.add_argument("--output", default="outputs/comparison_results.json")
    parser.add_argument("--plot-dir", default="outputs/figures")
    args = parser.parse_args()

    ga_params = {**GA_PARAMS, **QUICK_GA} if args.quick else GA_PARAMS
    cem_params = {**CEM_PARAMS, **QUICK_CEM} if args.quick else CEM_PARAMS
    runs = min(args.runs, 2) if args.quick else args.runs
    circuits = args.circuits[:1] if args.quick else args.circuits

    profiles = {}
    results = []
    for circuit in circuits:
        profile = load_profile(Path(args.profiles_dir) / f"{circuit.lower()}_profile.json")
        profiles[circuit] = profile
        print(f"[{circuit}] loaded profile: {profile.total_laps} laps")
        for i in range(runs):
            seed = args.seed + i
            for algo in ["ga", "cem"]:
                res = run_once(circuit, profile, algo, seed, ga_params, cem_params)
                results.append(res)
                print(f"[{circuit}] {algo} run {i + 1}/{runs}: {res['best_fitness']:.2f}s")

    summary = summarize(results)
    payload = {"results": results, "summary": summary}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(f"Saved {len(results)} runs to {args.output}")
    print(json.dumps(summary, indent=2))

    if args.plot_dir:
        plot_results(payload, profiles, args.plot_dir)
        print(f"Figures in {args.plot_dir}")


if __name__ == "__main__":
    main()
