import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.circuit_profile import CircuitProfile
from src.ga import GAParams, run_ga
from src.cem import CEMParams, run_cem
from src.plots import plot_results
from src.race_model import PitStrategy
from src.strategy_utils import dry_compounds, evaluate


GA_PARAMS = dict(pop_size=60, max_generations=30, mut_rate=0.2, cx_rate=0.8,
                 tournament_size=3, elitism_count=2, n_scenarios=15, max_pits=3, n_jobs=1)
CEM_PARAMS = dict(pop_size=200, max_iterations=30, elite_ratio=0.1,
                  learning_rate=0.7, max_pits=3, n_scenarios=15, n_jobs=1)
QUICK_GA = dict(pop_size=20, max_generations=5, n_scenarios=5)
QUICK_CEM = dict(pop_size=40, max_iterations=5, n_scenarios=5)

REEVAL_SEED = 20260731


def _json_safe(obj):
    """Recursively convert non-finite floats to null (no Infinity/NaN literals)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def dump_payload(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2))


def load_profile(path: Path) -> CircuitProfile:
    try:
        profile = CircuitProfile.load(str(path))
    except FileNotFoundError as e:
        raise ValueError(f"{path}: profile not found") from e
    except (KeyError, json.JSONDecodeError) as e:
        raise ValueError(f"{path}: could not load profile: {e}") from e
    errors = profile.validate()
    if errors:
        raise ValueError(f"{path}: invalid profile: {errors}")
    return profile


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError(f"expected >= 1, got {ivalue}")
    return ivalue


def _non_negative_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 0:
        raise argparse.ArgumentTypeError(f"expected >= 0, got {ivalue}")
    return ivalue


def _load_checkpoint(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def run_once(circuit_name, profile, algo, seed, ga_params, cem_params):
    rng = np.random.default_rng(seed)
    if algo == "ga":
        result = run_ga(profile, GAParams(**ga_params), rng)
        n_scenarios = ga_params.get("n_scenarios", 15)
        n_evals_total = getattr(result, "n_evals_total", result.n_evals)
    else:
        result = run_cem(profile, CEMParams(**cem_params), rng)
        n_scenarios = cem_params.get("n_scenarios", 15)
        n_evals_total = result.n_evals
    return {
        "circuit": circuit_name,
        "algo": algo,
        "seed": seed,
        "best_fitness": result.best_fitness,
        "n_stints": result.best_strategy.n_stints,
        "n_pits": result.best_strategy.n_pits,
        "compounds": result.best_strategy.compounds,
        "pit_laps": result.best_strategy.pit_laps,
        "n_evals": result.n_evals,
        "n_evals_total": n_evals_total,
        "n_simulations": n_evals_total * n_scenarios,
        "n_simulations_real": result.n_evals * n_scenarios,
        "cache_hits": max(0, n_evals_total - result.n_evals),
        "history": [
            {"x": r.generation if hasattr(r, "generation") else r.iteration,
             "best": r.best_fitness, "mean": r.mean_fitness}
            for r in result.history
        ],
    }


def match_ga_budget(ga_params: dict, cem_params: dict) -> dict:
    """Scale GA pop/gens so its eval budget matches CEM's total budget."""
    target = cem_params["pop_size"] * cem_params["max_iterations"] * cem_params["max_pits"]
    current = ga_params["pop_size"] * ga_params["max_generations"]
    if target <= current:
        return dict(ga_params)
    ratio = (target / current) ** 0.5
    pop = max(10, int(round(ga_params["pop_size"] * ratio)))
    gens = max(5, int(round(ga_params["max_generations"] * ratio)))
    return {**ga_params, "pop_size": pop, "max_generations": gens}


def reevaluate(result: dict, profile: CircuitProfile, n_scenarios: int) -> dict:
    """Re-evaluate the best strategy with a fixed high-scenario budget (low noise, comparable)."""
    strategy = PitStrategy(compounds=result["compounds"], pit_laps=result["pit_laps"],
                           initial_fuel_kg=profile.total_fuel_kg)
    rng = np.random.default_rng(REEVAL_SEED)
    result["reeval_fitness"] = evaluate(profile, strategy, n_scenarios, rng)
    return result


def _baselines_for(profile: CircuitProfile) -> dict[str, PitStrategy]:
    total = profile.total_laps
    third, two_third = total // 3, 2 * total // 3
    half = total // 2
    quarter = total // 4
    candidates = {
        "even_2stop_SMH": PitStrategy(["SOFT", "MEDIUM", "HARD"], [third, two_third], profile.total_fuel_kg),
        "even_2stop_HHM": PitStrategy(["HARD", "HARD", "MEDIUM"], [third, two_third], profile.total_fuel_kg),
        "even_1stop_HM": PitStrategy(["HARD", "MEDIUM"], [half], profile.total_fuel_kg),
        "even_3stop_SMHS": PitStrategy(["SOFT", "MEDIUM", "HARD", "SOFT"], [quarter, half, 3 * quarter], profile.total_fuel_kg),
    }
    usable = set(dry_compounds(profile))
    return {label: s for label, s in candidates.items() if set(s.compounds) <= usable}


def compute_baselines(profile: CircuitProfile, n_scenarios: int, seed: int = REEVAL_SEED) -> dict[str, float]:
    """Fitness of naive even-split strategies.

    Each baseline gets a fresh rng at `seed` (defaults to REEVAL_SEED), the same
    scheme `reevaluate` uses, so baselines share the identical scenario draws
    with re-evaluated results (common random numbers -> fair comparison).

    Baselines that cannot be evaluated (e.g., exceed compound max_laps and thus
    return inf) are omitted, so the payload never contains JSON `Infinity`.
    """
    out = {}
    for label, strategy in _baselines_for(profile).items():
        fitness = evaluate(profile, strategy, n_scenarios, np.random.default_rng(seed))
        if math.isfinite(fitness):
            out[label] = fitness
    return out


def summarize(results, metric="best_fitness"):
    out = {}
    for circuit in sorted({r["circuit"] for r in results}):
        out[circuit] = {}
        ga_vals = sorted(r[metric] for r in results
                         if r["circuit"] == circuit and r["algo"] == "ga"
                         and math.isfinite(r[metric]))
        cem_vals = sorted(r[metric] for r in results
                          if r["circuit"] == circuit and r["algo"] == "cem"
                          and math.isfinite(r[metric]))
        for algo, vals in [("ga", ga_vals), ("cem", cem_vals)]:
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
        mw = {"u": None, "p_value": None, "significant": False, "winner": None}
        if len(ga_vals) >= 3 and len(cem_vals) >= 3:
            from scipy.stats import mannwhitneyu
            u, p = mannwhitneyu(ga_vals, cem_vals, alternative="two-sided", method="asymptotic")
            mw["u"] = float(u)
            mw["p_value"] = float(p)
            if p < 0.05:
                mw["significant"] = True
                g_med, c_med = np.median(ga_vals), np.median(cem_vals)
                if g_med < c_med:
                    mw["winner"] = "ga"
                elif c_med < g_med:
                    mw["winner"] = "cem"
                # equal medians -> winner stays None (tie)
        out[circuit]["mannwhitneyu"] = mw

        # Paired test + effect size: re-evaluated results are paired by seed
        # (both algos run the same fixed scenario draws), so a signed-rank test
        # exploits the pairing and the effect size reports the practical gap.
        paired = []
        ga_by_seed = {r["seed"]: r[metric] for r in results
                      if r["circuit"] == circuit and r["algo"] == "ga"
                      and "seed" in r and math.isfinite(r[metric])}
        cem_by_seed = {r["seed"]: r[metric] for r in results
                       if r["circuit"] == circuit and r["algo"] == "cem"
                       and "seed" in r and math.isfinite(r[metric])}
        for seed in sorted(set(ga_by_seed) & set(cem_by_seed)):
            paired.append((ga_by_seed[seed], cem_by_seed[seed]))
        w = {"statistic": None, "p_value": None, "significant": False, "winner": None}
        effect = {"mean_rel_diff": None, "median_rel_diff": None, "n_pairs": len(paired)}
        if len(paired) >= 3:
            from scipy.stats import wilcoxon
            diffs = [g - c for g, c in paired]
            try:
                stat, p = wilcoxon(diffs, alternative="two-sided")
            except ValueError:
                stat, p = None, None
            w["statistic"] = float(stat) if stat is not None else None
            w["p_value"] = float(p) if p is not None else None
            if p is not None and p < 0.05:
                w["significant"] = True
                g_med, c_med = np.median([g for g, _ in paired]), np.median([c for _, c in paired])
                if g_med < c_med:
                    w["winner"] = "ga"
                elif c_med < g_med:
                    w["winner"] = "cem"
            c_med = np.median([c for _, c in paired]) if paired else None
            if c_med and c_med > 0:
                effect["mean_rel_diff"] = float(np.mean(diffs) / c_med)
                effect["median_rel_diff"] = float(np.median(diffs) / c_med)
        out[circuit]["wilcoxon"] = w
        out[circuit]["effect_size"] = effect
    return out


def merge_shards(shard_paths, output: Path, plot_dir, profiles_dir):
    """Merge checkpoint shard files into a single payload (dedupe by circuit/algo/seed)."""
    results, baselines = [], {}
    for sp in shard_paths:
        data = _load_checkpoint(Path(sp))
        results.extend(data.get("results", []))
        baselines.update(data.get("baselines", {}))
    seen, dedup = set(), []
    for r in results:
        key = (r["circuit"], r["algo"], r["seed"])
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    metric = "reeval_fitness" if any("reeval_fitness" in r for r in dedup) else "best_fitness"
    summary = summarize(dedup, metric=metric)
    payload = {"results": dedup, "summary": summary}
    if baselines:
        payload["baselines"] = baselines
    dump_payload(payload, output)
    if plot_dir:
        profiles = {}
        for circuit in sorted({r["circuit"] for r in dedup}):
            profiles[circuit] = load_profile(Path(profiles_dir) / f"{circuit.lower()}_profile.json")
        plot_results(payload, profiles, plot_dir)
        print(f"Figures in {plot_dir}", flush=True)
    print(f"Merged {len(dedup)} runs -> {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run GA vs CEM comparison across circuits")
    parser.add_argument("--circuits", nargs="+", default=["Spain", "Monza"])
    parser.add_argument("--profiles-dir", default="data/profiles")
    parser.add_argument("--runs", type=_positive_int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="tiny params for smoke testing")
    parser.add_argument("--budget-fair", action="store_true",
                        help="scale GA pop/gens to match CEM's total eval budget")
    parser.add_argument("--reeval-scenarios", type=_non_negative_int, default=0,
                        help="re-evaluate best strategies with N scenarios for a low-noise comparison")
    parser.add_argument("--baselines", action="store_true",
                        help="evaluate naive even-split baselines per circuit")
    parser.add_argument("--output", default="outputs/comparison_results.json")
    parser.add_argument("--plot-dir", default="outputs/figures")
    parser.add_argument("--n-jobs", type=_positive_int, default=1,
                        help="parallel workers for Monte-Carlo evaluation (GA and CEM)")
    parser.add_argument("--merge-shards", nargs="+", metavar="SHARD", default=None,
                        help="merge checkpoint shard files into --output and exit")
    args = parser.parse_args()

    if args.merge_shards:
        merge_shards(args.merge_shards, Path(args.output), args.plot_dir, args.profiles_dir)
        return

    ga_params = {**GA_PARAMS, **QUICK_GA} if args.quick else GA_PARAMS
    cem_params = {**CEM_PARAMS, **QUICK_CEM} if args.quick else CEM_PARAMS
    ga_params = {**ga_params, "n_jobs": args.n_jobs}
    cem_params = {**cem_params, "n_jobs": args.n_jobs}
    if args.budget_fair:
        ga_params = match_ga_budget(ga_params, cem_params)
    runs = min(args.runs, 2) if args.quick else args.runs
    circuits = args.circuits[:1] if args.quick else args.circuits

    metric = "reeval_fitness" if args.reeval_scenarios else "best_fitness"
    cp = _load_checkpoint(Path(args.output))
    results = list(cp.get("results", []))
    baselines = dict(cp.get("baselines", {}))
    existing = {(r["circuit"], r["algo"], r["seed"]) for r in results}

    profiles = {}
    for circuit in circuits:
        profile = load_profile(Path(args.profiles_dir) / f"{circuit.lower()}_profile.json")
        profiles[circuit] = profile
        print(f"[{circuit}] loaded profile: {profile.total_laps} laps", flush=True)
        missing = [i for i in range(runs)
                   if any((circuit, algo, args.seed + i) not in existing for algo in ["ga", "cem"])]
        if len(missing) < runs:
            print(f"[{circuit}] resume: {runs - len(missing)} of {runs} seeds already in checkpoint", flush=True)
        for i in missing:
            seed = args.seed + i
            for algo in ["ga", "cem"]:
                res = run_once(circuit, profile, algo, seed, ga_params, cem_params)
                results.append(res)
                existing.add((circuit, algo, seed))
                print(f"[{circuit}] {algo} run {i + 1}/{runs}: {res['best_fitness']:.2f}s", flush=True)
        if args.reeval_scenarios:
            for r in [r for r in results if r["circuit"] == circuit and "reeval_fitness" not in r]:
                reevaluate(r, profile, args.reeval_scenarios)
        if args.baselines and circuit not in baselines:
            base_budget = args.reeval_scenarios or cem_params["n_scenarios"]
            baselines[circuit] = compute_baselines(profile, base_budget)
        # BUG FIX (2026-08-20): Previously summarize() was called BEFORE dump_payload().
        # If summarize crashed (e.g., scipy import error), the entire circuit's runs
        # were lost because no checkpoint was written. Now we write the checkpoint
        # with results+baselines FIRST, then attempt summarize and update the file.
        # This guarantees expensive GA/CEM runs are preserved even if summarize fails.
        payload = {"results": results}
        if baselines:
            payload["baselines"] = baselines
        dump_payload(payload, Path(args.output))
        print(f"[{circuit}] checkpoint written: {len(results)} runs -> {args.output}", flush=True)
        try:
            payload["summary"] = summarize(results, metric=metric)
            dump_payload(payload, Path(args.output))
        except Exception as e:
            print(f"[{circuit}] warning: summarize failed: {e}", flush=True)

    summary = summarize(results, metric=metric)
    payload = {"results": results, "summary": summary}
    if baselines:
        payload["baselines"] = baselines
    dump_payload(payload, Path(args.output))
    print(f"Saved {len(results)} runs to {args.output}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.plot_dir:
        plot_results(payload, profiles, args.plot_dir)
        print(f"Figures in {args.plot_dir}", flush=True)


if __name__ == "__main__":
    main()
