from typing import List

import numpy as np

from src.circuit_profile import CircuitProfile
from src.race_model import PitStrategy, validate_strategy, compute_fitness


def dry_compounds(profile: CircuitProfile) -> List[str]:
    return list(profile.compounds.keys())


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
