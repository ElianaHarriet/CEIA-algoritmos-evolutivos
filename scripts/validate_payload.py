"""Validate an experiment payload before reporting.

Checks that a merged `run_comparison` payload is internally consistent:
- expected structure (results/summary/baselines)
- correct circuit x algo x seed coverage (no duplicates, no gaps)
- no non-finite literals anywhere (Infinity/NaN/None in numeric fields)
- per-circuit summary stats are computed (median, mean, n, wilcoxon, effect_size)
- optional: report n_simulations_real and cache_hits per algo to expose the
  real (non-cache) simulation budget before claiming budget fairness.

Usage:
    uv run python scripts/validate_payload.py outputs/experiment_standard.json
    uv run python scripts/validate_payload.py --expect-runs 420 <file>
Exit code 0 = valid, 1 = violations found (prints each one).
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path


def _walk(obj, path=""):
    """Yield (path, value) for numerics and nested structures."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield (path, obj)


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_payload(payload: dict, expect_runs: int | None = None) -> list[str]:
    errors = []

    for key in ["results", "summary"]:
        if key not in payload:
            errors.append(f"missing top-level key '{key}'")
    if "results" not in payload or "summary" not in payload:
        return errors

    results = payload["results"]
    if not isinstance(results, list):
        errors.append("'results' is not a list")
        return errors

    # 1) Non-finite literals (JSON has no Infinity/NaN; None leaks are a bug).
    for path, v in _walk(payload):
        if _is_number(v) and not math.isfinite(v):
            errors.append(f"non-finite number at {path}: {v!r}")
        if v is None:
            # Allow None only in optional flag-like fields of the summary
            # (e.g. wilcoxon of non-significant / baseline-free circuits).
            if "wilcoxon" in path or "mannwhitneyu" in path:
                continue
            errors.append(f"unexpected null at {path}")

    # 2) Per-run required keys and metrics.
    required = ["circuit", "algo", "seed", "best_fitness", "n_evals",
                "n_evals_total", "n_simulations_real", "cache_hits",
                "compounds", "pit_laps"]
    for i, r in enumerate(results):
        for k in required:
            if k not in r:
                errors.append(f"result[{i}] missing '{k}'")
        if "best_fitness" in r and not math.isfinite(r["best_fitness"]):
            errors.append(f"result[{i}] best_fitness is not finite")
        if "n_simulations_real" in r and r["n_simulations_real"] <= 0:
            errors.append(f"result[{i}] n_simulations_real <= 0")
        if all(k in r for k in ["n_evals_total", "n_evals", "cache_hits"]):
            if r["cache_hits"] != max(0, r["n_evals_total"] - r["n_evals"]):
                errors.append(
                    f"result[{i}] cache_hits inconsistent with n_evals_total-n_evals"
                )

    # 3) Coverage: every circuit x algo x seed present exactly once.
    keys = Counter((r["circuit"], r["algo"], r["seed"]) for r in results
                   if all(k in r for k in required))
    dup = [k for k, c in keys.items() if c > 1]
    for k in dup:
        errors.append(f"duplicate run key {k} ({keys[k]}x)")
    n_circuits = len({r["circuit"] for r in results})
    n_seeds = len({r["seed"] for r in results})
    expected_per_algo = n_circuits * n_seeds
    for algo in ["ga", "cem"]:
        # count distinct (circuit, seed) pairs per algo
        present = sum(1 for (c, a, s) in keys if a == algo)
        if present != expected_per_algo:
            errors.append(
                f"algo '{algo}': expected {expected_per_algo} runs "
                f"({n_circuits} circuits x {n_seeds} seeds), got {present}"
            )

    if expect_runs is not None and len(results) != expect_runs:
        errors.append(f"expected {expect_runs} runs, got {len(results)}")

    # 4) Summary consistency.
    circuits_results = {r["circuit"] for r in results}
    if set(payload["summary"].keys()) != circuits_results:
        missing = circuits_results - set(payload["summary"].keys())
        extra = set(payload["summary"].keys()) - circuits_results
        if missing:
            errors.append(f"summary missing circuits: {sorted(missing)}")
        if extra:
            errors.append(f"summary has extra circuits: {sorted(extra)}")

    for circuit, stats in payload["summary"].items():
        for algo in ["ga", "cem"]:
            if algo not in stats:
                errors.append(f"summary[{circuit}] missing '{algo}' stats")
                continue
            for field in ["median", "mean", "q1", "q3"]:
                if field not in stats[algo]:
                    errors.append(f"summary[{circuit}][{algo}] missing '{field}'")
        for block in ["mannwhitneyu", "wilcoxon", "effect_size"]:
            if block not in stats:
                errors.append(f"summary[{circuit}] missing '{block}'")

    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    parser.add_argument("--expect-runs", type=int, default=None)
    args = parser.parse_args(argv)

    payload = json.loads(args.payload.read_text())
    errors = validate_payload(payload, expect_runs=args.expect_runs)

    n = len(payload.get("results", []))
    print(f"payload: {args.payload} ({n} runs)")

    # Real budget report.
    rl = payload.get("results", [])
    if rl and all("n_simulations_real" in r for r in rl):
        by_algo = {}
        for r in rl:
            by_algo.setdefault(r["algo"], []).append(
                (r["n_simulations_real"], r["n_evals_total"])
            )
        print("  real simulation budget (+ nominal evals incl. cache):")
        for algo, items in sorted(by_algo.items()):
            real = sum(s for s, _ in items)
            nominal = sum(e for _, e in items)
            print(f"    {algo}: real={real} nominal={nominal} cache_ratio={nominal/max(real, 1):.2f}")

    if not errors:
        print("OK: payload valid")
        return 0
    print(f"FAIL: {len(errors)} violation(s)")
    for e in errors:
        print(f"  - {e}")
    return 1


if __name__ == "__main__":
    sys.exit(main())