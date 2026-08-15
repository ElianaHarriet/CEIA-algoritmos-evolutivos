from dataclasses import dataclass
from typing import List

import math
import numpy as np

from src.circuit_profile import CircuitProfile
from src.race_model import PitStrategy
from src.strategy_utils import dry_compounds, make_strategy, fix_pit_laps, is_valid, evaluate, fallback_strategy


@dataclass
class GAParams:
    pop_size: int = 100
    max_generations: int = 50
    mut_rate: float = 0.2
    cx_rate: float = 0.8
    tournament_size: int = 3
    elitism_count: int = 2
    n_scenarios: int = 100
    max_pits: int = 3
    n_jobs: int = 1


def random_strategy(profile: CircuitProfile, rng: np.random.Generator, max_pits: int) -> PitStrategy:
    """Sample a random (likely valid) strategy with 1..max_pits pits and random compounds."""
    dry = dry_compounds(profile)
    total = profile.total_laps
    if total < 2 or not dry:
        return fallback_strategy(profile)
    n_pits_max = min(max_pits, total - 1)
    if n_pits_max < 1:
        return fallback_strategy(profile)
    for _ in range(500):
        n_pits = int(rng.integers(1, n_pits_max + 1))
        laps = sorted(int(l) for l in rng.choice(np.arange(1, total), size=n_pits, replace=False))
        compounds = [str(dry[int(rng.integers(0, len(dry)))]) for _ in range(n_pits + 1)]
        strat = make_strategy(profile, compounds, laps)
        if is_valid(profile, strat):
            return strat
    return fallback_strategy(profile)


def mutate(profile: CircuitProfile, strategy: PitStrategy, rng: np.random.Generator, max_pits: int) -> PitStrategy:
    """Random mutation (compound swap, lap shift, add/remove pit); reverts if invalid."""
    dry = dry_compounds(profile)
    m = int(rng.integers(0, 4))
    candidate = strategy
    if m == 0:
        i = int(rng.integers(0, strategy.n_stints))
        others = [c for c in dry if c != strategy.compounds[i]]
        if others:
            compounds = strategy.compounds.copy()
            compounds[i] = str(others[int(rng.integers(0, len(others)))])
            candidate = make_strategy(profile, compounds, strategy.pit_laps.copy())
    elif m == 1 and strategy.n_pits >= 1:
        i = int(rng.integers(0, strategy.n_pits))
        shift = int(rng.choice([-3, -2, -1, 1, 2, 3]))
        laps = strategy.pit_laps.copy()
        laps[i] += shift
        laps = fix_pit_laps(profile, laps)
        if len(laps) != len(strategy.compounds) - 1:
            candidate = strategy
        else:
            candidate = make_strategy(profile, strategy.compounds.copy(), laps)
    elif m == 2 and strategy.n_pits < max_pits:
        stint_idx = int(rng.integers(0, strategy.n_stints))
        start = strategy.pit_laps[stint_idx - 1] + 1 if stint_idx > 0 else 1
        end = strategy.pit_laps[stint_idx] if stint_idx < strategy.n_pits else profile.total_laps - 1
        if end > start:
            new_lap = int(rng.integers(start, end + 1))
            laps = strategy.pit_laps.copy()
            laps.insert(stint_idx, new_lap)
            compounds = strategy.compounds.copy()
            compounds.insert(stint_idx + 1, compounds[stint_idx])
            laps = fix_pit_laps(profile, laps)
            if len(laps) != len(compounds) - 1:
                candidate = strategy
            else:
                candidate = make_strategy(profile, compounds, laps)
    elif m == 3 and strategy.n_pits >= 1:
        i = int(rng.integers(0, strategy.n_pits))
        compounds = strategy.compounds.copy()
        compounds.pop(i + 1)
        laps = strategy.pit_laps.copy()
        laps.pop(i)
        candidate = make_strategy(profile, compounds, laps)
    return candidate if is_valid(profile, candidate) else strategy


def _combine(profile: CircuitProfile, lead: PitStrategy, tail: PitStrategy, k: int) -> PitStrategy:
    """Child = lead's first k stints + tail's remaining stints, lap-scaled into the lead's gap."""
    total = profile.total_laps
    compounds = lead.compounds[:k] + tail.compounds[k:]
    lead_after = lead.pit_laps[k - 1]
    tail_start = tail.pit_laps[k - 1]
    tail_bounds = tail.pit_laps[k - 1:] + [total]

    def scaled(b):
        frac = (b - tail_start) / (total - tail_start) if total > tail_start else 1.0
        return int(round(lead_after + frac * (total - lead_after)))

    tail_scaled = [scaled(b) for b in tail_bounds[:-1]]
    pit_laps = fix_pit_laps(profile, lead.pit_laps[:k - 1] + tail_scaled)
    if len(pit_laps) != len(compounds) - 1:
        return lead
    strat = make_strategy(profile, compounds, pit_laps)
    return strat if is_valid(profile, strat) else lead


def crossover(profile: CircuitProfile, p1: PitStrategy, p2: PitStrategy, rng: np.random.Generator):
    """1-point crossover over stints; returns two children (valid, else copy of a parent)."""
    if min(p1.n_stints, p2.n_stints) < 2:
        return p1, p2
    k = int(rng.integers(1, min(p1.n_stints, p2.n_stints)))
    return _combine(profile, p1, p2, k), _combine(profile, p2, p1, k)


@dataclass
class GenerationRecord:
    generation: int
    best_fitness: float
    mean_fitness: float
    worst_fitness: float


@dataclass
class GAResult:
    best_strategy: PitStrategy
    best_fitness: float
    history: List[GenerationRecord]
    n_generations: int
    n_evals: int = 0
    n_evals_total: int = 0


def tournament_select(fitnesses: List[float], tournament_size: int, rng: np.random.Generator) -> int:
    """Return index of the best among tournament_size random samples.

    Invalid (inf) strategies are excluded from the pool when possible so a
    degenerate solution never dominates selection.
    """
    if not fitnesses:
        raise ValueError("tournament_select called with empty fitnesses")
    finite_idx = [i for i, f in enumerate(fitnesses) if math.isfinite(f)]
    pool = finite_idx if len(finite_idx) >= 2 else list(range(len(fitnesses)))
    k = min(tournament_size, len(pool))
    idx = rng.choice(pool, size=k, replace=False)
    best_i, best_f = None, math.inf
    for i in idx:
        if fitnesses[i] <= best_f:
            best_f, best_i = fitnesses[i], i
    return best_i


def run_ga(profile: CircuitProfile, params: GAParams, rng: np.random.Generator) -> GAResult:
    if params.max_pits < 1:
        raise ValueError(f"GAParams.max_pits must be >= 1, got {params.max_pits}")
    pop = [random_strategy(profile, rng, params.max_pits) for _ in range(params.pop_size)]
    cache = {}
    history: List[GenerationRecord] = []
    best_strategy, best_fitness = None, math.inf
    n_evals = 0
    n_evals_total = 0

    def fitness_of(s):
        nonlocal n_evals, n_evals_total
        n_evals_total += 1
        key = (tuple(s.compounds), tuple(s.pit_laps), s.initial_fuel_kg)
        if key not in cache:
            cache[key] = evaluate(profile, s, params.n_scenarios, rng, params.n_jobs)
            n_evals += 1
        return cache[key]
    for gen in range(params.max_generations):
        fitnesses = [fitness_of(s) for s in pop]
        finite = [f for f in fitnesses if math.isfinite(f)]
        gen_best = float(min(finite)) if finite else math.inf
        gen_mean = float(np.mean(finite)) if finite else math.inf
        gen_worst = float(max(finite)) if finite else math.inf
        history.append(GenerationRecord(gen, gen_best, gen_mean, gen_worst))

        if gen_best < best_fitness:
            best_fitness = gen_best
            best_strategy = pop[int(np.argmin(fitnesses))]

        elite_idx = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i])[:params.elitism_count]
        next_pop = [pop[i] for i in elite_idx]
        while len(next_pop) < params.pop_size:
            p1 = pop[tournament_select(fitnesses, params.tournament_size, rng)]
            p2 = pop[tournament_select(fitnesses, params.tournament_size, rng)]
            if rng.random() < params.cx_rate:
                c1, c2 = crossover(profile, p1, p2, rng)
            else:
                c1, c2 = p1, p2
            if rng.random() < params.mut_rate:
                c1 = mutate(profile, c1, rng, params.max_pits)
            if rng.random() < params.mut_rate:
                c2 = mutate(profile, c2, rng, params.max_pits)
            next_pop.append(c1)
            if len(next_pop) < params.pop_size:
                next_pop.append(c2)
        pop = next_pop

    if best_strategy is None:
        fitnesses = [fitness_of(s) for s in pop]
        best_idx = int(np.argmin(fitnesses))
        best_strategy, best_fitness = pop[best_idx], float(fitnesses[best_idx])

    return GAResult(best_strategy, best_fitness, history, len(history), n_evals, n_evals_total)
