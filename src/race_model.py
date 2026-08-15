from dataclasses import dataclass
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from statistics import mean
import numpy as np

from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix

SCPeriod = Tuple[int, int]
SC_PENALTY_PER_LAP = 5.0


def _stationary_distribution(trans_probs: list[list[float]], n_steps: int = 100) -> list[float]:
    n = len(trans_probs)
    pi = np.ones(n) / n
    for _ in range(n_steps):
        pi = pi @ np.array(trans_probs)
    return pi.tolist()


def _initial_weather_distribution(matrix: WeatherMatrix) -> list[float]:
    """Initial state distribution for weather sampling.

    Uses the empirical dry_ratio when available (robust to degenerate/absorbing
    transition matrices, where the stationary distribution is not meaningful).
    """
    n_states = len(matrix.states)
    if "dry" in matrix.states and 0.0 <= matrix.dry_ratio <= 1.0:
        dry_idx = matrix.states.index("dry")
        init = [0.0] * n_states
        init[dry_idx] = matrix.dry_ratio
        if n_states > 1:
            others = (1.0 - matrix.dry_ratio) / (n_states - 1)
            for i in range(n_states):
                if i != dry_idx:
                    init[i] = others
        return init
    return _stationary_distribution(matrix.transition_probs)


def sample_weather_sequence(matrix: WeatherMatrix, total_laps: int, rng: np.random.Generator) -> List[str]:
    n_states = len(matrix.states)
    init_probs = _initial_weather_distribution(matrix)
    idx = int(rng.choice(n_states, p=init_probs))
    seq = [matrix.states[idx]]
    for _ in range(1, total_laps):
        probs = matrix.transition_probs[idx]
        idx = rng.choice(n_states, p=probs)
        seq.append(matrix.states[idx])
    return seq


def sample_sc_events(
    total_laps: int,
    sc_probability: float,
    weather_sequence: List[str],
    rng: np.random.Generator,
    weather_sc_factors: dict | None = None,
    min_lap: int = 2,
) -> List[SCPeriod]:
    if weather_sc_factors is None:
        weather_sc_factors = {"dry": 1.0, "intermediate": 1.5, "wet": 2.0}

    sc_active_until = -1
    events = []

    for lap in range(total_laps):
        if lap < min_lap:
            continue
        if lap < sc_active_until:
            continue

        state = weather_sequence[lap]
        factor = weather_sc_factors.get(state, 1.0)
        prob = sc_probability * factor

        if rng.random() < prob:
            duration = rng.integers(2, 5)
            events.append((lap, duration))
            sc_active_until = lap + duration

    return events


@dataclass
class PitStrategy:
    compounds: List[str]
    pit_laps: List[int]
    initial_fuel_kg: float = 110.0

    def __post_init__(self):
        if len(self.compounds) != len(self.pit_laps) + 1:
            raise ValueError(
                f"compounds must have exactly {len(self.pit_laps) + 1} elements, "
                f"got {len(self.compounds)}"
            )
        for lap in self.pit_laps:
            if lap < 1:
                raise ValueError(
                    "pit_laps must be between 1 and total_laps - 1, "
                    f"got {lap}"
                )
        for i in range(len(self.pit_laps) - 1):
            if self.pit_laps[i] >= self.pit_laps[i + 1]:
                raise ValueError(
                    "pit_laps must be strictly increasing, "
                    f"got {self.pit_laps}"
                )

    @property
    def n_stints(self) -> int:
        return len(self.compounds)

    @property
    def n_pits(self) -> int:
        return len(self.pit_laps)


@dataclass
class LapRecord:
    lap_number: int
    compound: str
    tyre_life: int
    lap_time: float
    fuel_before_lap: float
    is_pit_lap: bool
    under_sc: bool


@dataclass
class RaceResult:
    laps: List[LapRecord]
    total_time: float
    n_pits: int
    final_fuel_kg: float


def _get_compound_params(profile: CircuitProfile, compound_name: str) -> CompoundParams | None:
    if compound_name in profile.compounds:
        return profile.compounds[compound_name]
    if compound_name in profile.wet_compounds:
        return profile.wet_compounds[compound_name]
    return None


def _weather_target_compound(
    weather: str,
    stint_dry_compound: str,
    wet_compounds: dict[str, CompoundParams],
) -> str:
    """Compound to mount given the weather: exact wet compound when fitted, the
    other wet compound as intermediate fallback, else the stint's dry compound
    (staying on dry tyres incurs the rain pace penalty instead)."""
    if weather == "dry":
        return stint_dry_compound
    preference = {"intermediate": ["INTERMEDIATE", "WET"], "wet": ["WET", "INTERMEDIATE"]}
    for name in preference.get(weather, []):
        cp = wet_compounds.get(name)
        if cp is not None and cp.n_samples > 0:
            return name
    return stint_dry_compound


def validate_strategy(profile: CircuitProfile, strategy: PitStrategy) -> list[str]:
    errors = []

    if strategy.initial_fuel_kg < 0 or strategy.initial_fuel_kg > profile.total_fuel_kg:
        errors.append(
            f"initial_fuel {strategy.initial_fuel_kg:.1f} out of range "
            f"[0, {profile.total_fuel_kg}]"
        )

    for lap in strategy.pit_laps:
        if lap >= profile.total_laps:
            errors.append(f"pit_lap {lap} >= total_laps {profile.total_laps}")

    all_valid = {**profile.compounds, **profile.wet_compounds}
    dry_sets = set(c for c in strategy.compounds if c in profile.compounds)
    if len(dry_sets) < 2:
        errors.append(
            f"at least 2 dry compounds required, got {len(dry_sets)}"
        )

    current_lap = 1
    for stint_idx in range(strategy.n_stints):
        compound_name = strategy.compounds[stint_idx]
        if compound_name not in all_valid:
            errors.append(f"unknown compound '{compound_name}' in stint {stint_idx}")
            if stint_idx < strategy.n_pits:
                current_lap = strategy.pit_laps[stint_idx] + 1
            else:
                current_lap = profile.total_laps + 1
            continue

        cp = all_valid[compound_name]
        max_laps_for_compound = cp.max_laps
        if stint_idx < strategy.n_pits:
            stint_end = strategy.pit_laps[stint_idx]
        else:
            stint_end = profile.total_laps

        stint_length = stint_end - current_lap + 1
        if stint_length > max_laps_for_compound:
            errors.append(
                f"stint {stint_idx} ({compound_name}) lasts {stint_length} laps, "
                f"exceeds max_laps {max_laps_for_compound:.0f}"
            )

        current_lap = stint_end + 1

    return errors


def simulate_race(
    profile: CircuitProfile,
    strategy: PitStrategy,
    weather_sequence: List[str],
    sc_events: List[SCPeriod] | None = None,
    sc_penalty_per_lap: float = SC_PENALTY_PER_LAP,
    auto_weather_pits: bool = True,
) -> RaceResult:
    total_laps = profile.total_laps
    fuel_per_lap = profile.total_fuel_kg / total_laps
    fuel_remaining = strategy.initial_fuel_kg
    pit_loss = profile.pit_loss_seconds
    fuel_effect = profile.fuel_effect_seconds_per_kg
    track_evol = profile.track_evolution_per_lap

    sc_laps = {l for start, d in (sc_events or []) for l in range(start, min(start + d, total_laps))}

    stint_dry_compound = strategy.compounds[0]
    mounted_compound = stint_dry_compound
    cpd = _get_compound_params(profile, mounted_compound)
    tyre_life = 1
    stint_idx = 0
    n_pits_actual = 0
    records = []
    total_time = 0.0

    for lap_num in range(1, total_laps + 1):
        weather = weather_sequence[lap_num - 1]
        planned_pit = (stint_idx < strategy.n_pits
                       and lap_num == strategy.pit_laps[stint_idx])

        if auto_weather_pits:
            target = _weather_target_compound(weather, stint_dry_compound, profile.wet_compounds)
            weather_pit = target != mounted_compound and lap_num > 1
        else:
            target = stint_dry_compound
            weather_pit = False

        pit_this_lap = planned_pit or weather_pit

        under_sc = lap_num in sc_laps
        fuel_before = fuel_remaining

        base = cpd.base_time * math.exp(cpd.alpha * tyre_life)
        if mounted_compound in profile.compounds and weather != "dry":
            base *= profile.weather_pace_factors.get(weather, 1.0)
        lap_time = (
            base
            + track_evol * (lap_num - 1)
            + fuel_effect * (fuel_before - profile.total_fuel_kg)
        )
        if pit_this_lap:
            lap_time += pit_loss
        if under_sc:
            lap_time += sc_penalty_per_lap

        records.append(LapRecord(
            lap_number=lap_num,
            compound=mounted_compound,
            tyre_life=tyre_life,
            lap_time=round(lap_time, 6),
            fuel_before_lap=round(fuel_before, 4),
            is_pit_lap=pit_this_lap,
            under_sc=under_sc,
        ))
        total_time += lap_time

        fuel_remaining -= fuel_per_lap
        if pit_this_lap:
            n_pits_actual += 1
            if planned_pit:
                stint_idx += 1
                if stint_idx < strategy.n_stints:
                    stint_dry_compound = strategy.compounds[stint_idx]
            if weather_pit:
                mounted_compound = target
            elif planned_pit:
                mounted_compound = _weather_target_compound(weather, stint_dry_compound, profile.wet_compounds)
            cpd = _get_compound_params(profile, mounted_compound)
            tyre_life = 0
        tyre_life += 1

    return RaceResult(
        laps=records,
        total_time=total_time,
        n_pits=n_pits_actual,
        final_fuel_kg=float(fuel_remaining),
    )


def _run_scenario(
    profile: CircuitProfile,
    strategy: PitStrategy,
    sc_penalty_per_lap: float,
    auto_weather_pits: bool,
    rng: np.random.Generator,
) -> float:
    weather = sample_weather_sequence(profile.weather_matrix, profile.total_laps, rng)
    sc_events = sample_sc_events(
        profile.total_laps, profile.safety_car_probability, weather, rng
    )
    result = simulate_race(
        profile, strategy, weather,
        sc_events=sc_events, sc_penalty_per_lap=sc_penalty_per_lap,
        auto_weather_pits=auto_weather_pits,
    )
    return result.total_time


def compute_fitness(
    profile: CircuitProfile,
    strategy: PitStrategy,
    rng: np.random.Generator,
    n_scenarios: int = 500,
    sc_penalty_per_lap: float = SC_PENALTY_PER_LAP,
    auto_weather_pits: bool = True,
    n_jobs: int = 1,
) -> float:
    if n_scenarios < 1:
        return math.inf

    errors = validate_strategy(profile, strategy)
    if errors:
        return math.inf

    rngs = [np.random.default_rng(rng.integers(0, 2**31)) for _ in range(n_scenarios)]

    if n_jobs == 1:
        total_times = [_run_scenario(profile, strategy, sc_penalty_per_lap, auto_weather_pits, rngs[i]) for i in range(n_scenarios)]
    else:
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            futures = {
                executor.submit(_run_scenario, profile, strategy, sc_penalty_per_lap, auto_weather_pits, rngs[i]): i
                for i in range(n_scenarios)
            }
            total_times = [None] * n_scenarios
            for future in as_completed(futures):
                total_times[futures[future]] = future.result()

    return float(mean(total_times))