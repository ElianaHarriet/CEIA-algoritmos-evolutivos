from typing import List

import numpy as np

from src.circuit_profile import CircuitProfile
from src.race_model import PitStrategy, validate_strategy, compute_fitness


def dry_compounds(profile: CircuitProfile) -> List[str]:
    return [c for c, cp in profile.compounds.items() if cp.max_laps > 0]


def make_strategy(profile: CircuitProfile, compounds: List[str], pit_laps: List[int]) -> PitStrategy:
    return PitStrategy(
        compounds=compounds,
        pit_laps=pit_laps,
        initial_fuel_kg=profile.total_fuel_kg,
    )


def fix_pit_laps(profile: CircuitProfile, laps: List[int]) -> List[int]:
    """Clamp/sort a list of pit laps into strictly increasing, in-range order."""
    fixed = []
    last = 0
    for lap in sorted(laps):
        lap = max(int(lap), last + 1)
        lap = min(lap, profile.total_laps - 1)
        if lap > last:
            fixed.append(lap)
            last = lap
    return fixed


def is_valid(profile: CircuitProfile, strategy: PitStrategy) -> bool:
    return not validate_strategy(profile, strategy)


def fallback_strategy(profile: CircuitProfile, n_pits: int = 2) -> PitStrategy:
    """Deterministic fallback: even split with cycling compounds, preferring n_pits.

    Returns a strategy valid under validate_strategy, or raises ValueError when the
    profile cannot support any valid strategy (e.g., fewer than 2 dry compounds or
    insufficient compound max_laps for the race distance).
    """
    total = profile.total_laps
    dry = dry_compounds(profile)
    if len(dry) < 2:
        raise ValueError(f"cannot build fallback strategy: need >= 2 dry compounds, got {len(dry)}")
    if total < 2:
        raise ValueError(f"cannot build fallback strategy: total_laps={total} < 2")
    for k in range(min(n_pits, total - 1), 0, -1):
        laps = fix_pit_laps(profile, [round((i + 1) * total / (k + 1)) for i in range(k)])
        compounds = [str(dry[i % len(dry)]) for i in range(len(laps) + 1)]
        strat = make_strategy(profile, compounds, laps)
        if is_valid(profile, strat):
            return strat
    raise ValueError(
        f"cannot build a valid fallback strategy for {profile.circuit_name}: "
        f"total_laps={total}, dry={dry}"
    )


def evaluate(
    profile: CircuitProfile,
    strategy: PitStrategy,
    n_scenarios: int,
    rng: np.random.Generator,
    n_jobs: int = 1,
) -> float:
    """Monte-Carlo expected race time; inf for invalid strategies."""
    eval_rng = np.random.default_rng(int(rng.integers(0, 2**31)))
    return compute_fitness(profile, strategy, eval_rng, n_scenarios=n_scenarios, n_jobs=n_jobs)
