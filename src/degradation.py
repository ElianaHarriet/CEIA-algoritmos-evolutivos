from dataclasses import dataclass
import numpy as np
import pandas as pd


FUEL_EFFECT_DEFAULT = 0.03
INITIAL_FUEL_DEFAULT = 110.0


@dataclass
class CompoundFit:
    compound: str
    delta: float
    degradation: float
    max_laps: float
    r_squared: float
    n_samples: int


@dataclass
class PooledDegradationResult:
    r_squared: float
    track_evolution_per_lap: float
    compounds: dict[str, CompoundFit]
    fuel_effect_seconds_per_kg: float
    fuel_consumption_kg: float
    n_samples: int
    n_drivers: int
    driver_offsets: dict[str, float]
    intercept_centered: float


def fit_compound_degradation(laps: pd.DataFrame, compound_name: str) -> CompoundFit:
    sub = laps[laps["Compound"] == compound_name].copy()
    if len(sub) < 5:
        raise ValueError(f"Not enough data for compound {compound_name}: {len(sub)} laps")

    x = sub["TyreLife"].values.astype(float)
    y = sub["LapTime_seconds"].values

    A = np.vstack([np.ones_like(x), x]).T
    coeffs, residuals, rank, s = np.linalg.lstsq(A, y, rcond=None)

    base_and_delta = coeffs[0]
    degradation = coeffs[1]

    y_pred = A @ coeffs
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - ss_res / ss_tot

    return CompoundFit(
        compound=compound_name,
        delta=base_and_delta,
        degradation=degradation,
        max_laps=float(x.max()),
        r_squared=r_squared,
        n_samples=len(sub),
    )


def fit_degradation_pooled(
    laps: pd.DataFrame,
    fuel_effect: float = FUEL_EFFECT_DEFAULT,
    initial_fuel: float = INITIAL_FUEL_DEFAULT,
) -> PooledDegradationResult:
    laps = laps[laps["Compound"].isin(["SOFT", "MEDIUM", "HARD"])].copy()

    total_laps = int(laps["LapNumber"].max())
    fuel_per_lap = initial_fuel / total_laps
    fuel_load = np.maximum(0, initial_fuel - fuel_per_lap * (laps["LapNumber"] - 1))
    lap_time_fc = laps["LapTime_seconds"].values - fuel_effect * fuel_load.values

    n = len(laps)
    is_med = (laps["Compound"] == "MEDIUM").values.astype(float)
    is_hard = (laps["Compound"] == "HARD").values.astype(float)
    tl = laps["TyreLife"].values.astype(float)
    ln = laps["LapNumber"].values.astype(float)

    cols = [
        np.ones(n),
        ln,
        is_med,
        is_hard,
        (laps["Compound"] == "SOFT").values.astype(float) * tl,
        is_med * tl,
        is_hard * tl,
    ]
    drivers = sorted(laps["Driver"].unique())
    for d in drivers[1:]:
        cols.append((laps["Driver"] == d).values.astype(float))

    X = np.column_stack(cols)
    y = lap_time_fc

    coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
    y_pred = X @ coeffs
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - ss_res / ss_tot

    evolution = float(coeffs[1])
    med_delta = float(coeffs[2])
    hard_delta = float(coeffs[3])
    soft_deg = float(coeffs[4])
    med_deg = float(coeffs[5])
    hard_deg = float(coeffs[6])

    coeffs_list = coeffs.tolist()
    driver_dummy_start = 7
    driver_offsets_list = coeffs_list[driver_dummy_start:]
    driver_offsets = {d: float(coeffs_list[driver_dummy_start + i]) for i, d in enumerate(drivers[1:])}
    driver_deviations = np.array([0.0] + driver_offsets_list)
    mean_deviation = float(np.mean(driver_deviations))
    intercept_centered = float(coeffs[0]) + mean_deviation

    compounds = {}
    for name in ["SOFT", "MEDIUM", "HARD"]:
        sub = laps[laps["Compound"] == name]
        if name == "SOFT":
            delta = 0.0
            deg = soft_deg
        elif name == "MEDIUM":
            delta = med_delta
            deg = med_deg
        else:
            delta = hard_delta
            deg = hard_deg
        compounds[name] = CompoundFit(
            compound=name,
            delta=delta,
            degradation=deg,
            max_laps=float(sub["TyreLife"].max()) if len(sub) > 0 else 0.0,
            r_squared=r_squared,
            n_samples=len(sub),
        )

    return PooledDegradationResult(
        r_squared=r_squared,
        track_evolution_per_lap=evolution,
        compounds=compounds,
        fuel_effect_seconds_per_kg=fuel_effect,
        fuel_consumption_kg=initial_fuel,
        n_samples=n,
        n_drivers=len(drivers),
        driver_offsets=driver_offsets,
        intercept_centered=intercept_centered,
    )
