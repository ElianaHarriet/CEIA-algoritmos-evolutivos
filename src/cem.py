from dataclasses import dataclass
from typing import List

import math
import numpy as np

from src.circuit_profile import CircuitProfile
from src.race_model import PitStrategy
from src.strategy_utils import dry_compounds, make_strategy, fix_pit_laps, evaluate, fallback_strategy


@dataclass
class CEMParams:
    pop_size: int = 500
    max_iterations: int = 50
    elite_ratio: float = 0.1
    learning_rate: float = 0.7
    max_pits: int = 3
    n_scenarios: int = 100
    n_jobs: int = 1


@dataclass
class CEMIterRecord:
    iteration: int
    best_fitness: float
    mean_fitness: float


@dataclass
class CEMResult:
    best_strategy: PitStrategy
    best_fitness: float
    history: List[CEMIterRecord]
    n_iterations: int
    n_pits_used: int
    n_evals: int = 0


def _init_distributions(profile: CircuitProfile, k: int, rng: np.random.Generator):
    """Uniform compound dists; pit-lap dists concentrated near even splits."""
    n_dry = len(dry_compounds(profile))
    total = profile.total_laps
    compound_dist = np.full((k + 1, n_dry), 1.0 / n_dry)
    pit_dist = []
    for i in range(k):
        target = (i + 1) * total / (k + 1)
        lap_idx = np.arange(1, total)
        weights = 1.0 / (1.0 + np.abs(lap_idx - target)) + 0.05
        pit_dist.append(weights / weights.sum())
    return compound_dist, pit_dist


def _even_laps(total: int, k: int) -> List[int]:
    return [round((i + 1) * total / (k + 1)) for i in range(k)]


def sample_strategy(
    profile: CircuitProfile,
    compound_dist: np.ndarray,
    pit_dist: List[np.ndarray],
    rng: np.random.Generator,
) -> PitStrategy:
    """Sample one strategy from the current CEM distributions (fixed k pits)."""
    dry = dry_compounds(profile)
    k = len(pit_dist)
    compounds = []
    for i in range(k + 1):
        j = int(rng.choice(len(dry), p=compound_dist[i]))
        compounds.append(str(dry[j]))
    for _ in range(50):
        laps = [int(rng.choice(np.arange(1, profile.total_laps), p=pd)) for pd in pit_dist]
        laps = fix_pit_laps(profile, laps)
        if len(laps) == k:
            break
    else:
        laps = fix_pit_laps(profile, _even_laps(profile.total_laps, k))
    return make_strategy(profile, compounds, laps)


def _select_elite_indices(fitnesses: List[float], elite_size: int) -> List[int]:
    """Indices of the best (smallest) finite-fitness strategies, up to elite_size."""
    order = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i])
    return [i for i in order if math.isfinite(fitnesses[i])][:elite_size]


def _update_distributions(
    profile: CircuitProfile,
    compound_dist: np.ndarray,
    pit_dist: List[np.ndarray],
    elites: List[PitStrategy],
    learning_rate: float,
) -> None:
    """Shift distributions toward the empirical elite distribution (in place)."""
    dry = dry_compounds(profile)
    k = len(pit_dist)
    total = profile.total_laps

    emp_compound = np.zeros_like(compound_dist)
    for s in elites:
        for st in range(k + 1):
            emp_compound[st, dry.index(s.compounds[st])] += 1
    for st in range(k + 1):
        if emp_compound[st].sum() > 0:
            emp_compound[st] /= emp_compound[st].sum()
        else:
            emp_compound[st] = compound_dist[st]
    compound_dist[:] = (1 - learning_rate) * compound_dist + learning_rate * emp_compound
    compound_dist[:] = compound_dist / compound_dist.sum(axis=1, keepdims=True)

    for j in range(k):
        emp = np.zeros(total - 1)
        for s in elites:
            if j < s.n_pits:
                emp[s.pit_laps[j] - 1] += 1
        if emp.sum() > 0:
            emp /= emp.sum()
        else:
            emp = pit_dist[j]
        pit_dist[j][:] = (1 - learning_rate) * pit_dist[j] + learning_rate * emp
        pit_dist[j][:] = pit_dist[j] / pit_dist[j].sum()


def _fallback_strategy(profile: CircuitProfile, k: int) -> PitStrategy:
    return fallback_strategy(profile, n_pits=k)


def _run_cem_k(profile: CircuitProfile, params: CEMParams, k: int, rng: np.random.Generator) -> CEMResult:
    compound_dist, pit_dist = _init_distributions(profile, k, rng)
    elite_size = max(1, int(params.pop_size * params.elite_ratio))
    best_strategy, best_fitness = None, math.inf
    history: List[CEMIterRecord] = []
    n_evals = 0

    for it in range(params.max_iterations):
        pop = [sample_strategy(profile, compound_dist, pit_dist, rng) for _ in range(params.pop_size)]
        fitnesses = []
        for s in pop:
            fitnesses.append(evaluate(profile, s, params.n_scenarios, rng, params.n_jobs))
            n_evals += 1
        elite_idx = _select_elite_indices(fitnesses, elite_size)
        if not elite_idx:
            continue
        if fitnesses[elite_idx[0]] < best_fitness:
            best_fitness, best_strategy = fitnesses[elite_idx[0]], pop[elite_idx[0]]
        finite = [f for f in fitnesses if math.isfinite(f)]
        history.append(CEMIterRecord(it, best_fitness, float(np.mean(finite)) if finite else math.inf))
        _update_distributions(profile, compound_dist, pit_dist,
                              [pop[i] for i in elite_idx], params.learning_rate)

    if best_strategy is None:
        fallback = None
        for kk in range(k, 0, -1):
            try:
                candidate = _fallback_strategy(profile, kk)
                if candidate is not None:
                    fallback = candidate
                    break
            except ValueError:
                continue
        if fallback is None:
            try:
                fallback = fallback_strategy(profile)
            except ValueError:
                raise ValueError(
                    f"CEM: no valid fallback strategy for {profile.circuit_name} "
                    f"(k={k}), cannot return a result"
                )
        best_strategy = fallback
        best_fitness = evaluate(profile, best_strategy, params.n_scenarios, rng, params.n_jobs)
        n_evals += 1
    return CEMResult(best_strategy, best_fitness, history, len(history), k, n_evals)


def run_cem(profile: CircuitProfile, params: CEMParams, rng: np.random.Generator) -> CEMResult:
    """Run CEM for each pit count 1..min(max_pits, total_laps-1) and return the best result."""
    if params.max_pits < 1:
        raise ValueError(f"CEMParams.max_pits must be >= 1, got {params.max_pits}")
    max_k = min(params.max_pits, profile.total_laps - 1)
    if max_k < 1:
        raise ValueError(f"Cannot run CEM: total_laps={profile.total_laps} leaves no room for pits")
    best = None
    total_evals = 0
    for k in range(1, max_k + 1):
        result = _run_cem_k(profile, params, k, rng)
        total_evals += result.n_evals
        if best is None or result.best_fitness < best.best_fitness:
            best = result
    best.n_evals = total_evals
    return best
