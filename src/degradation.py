from dataclasses import dataclass, field
import numpy as np
import pandas as pd


FUEL_EFFECT_DEFAULT = 0.03
INITIAL_FUEL_DEFAULT = 110.0


@dataclass
class CompoundFit:
    compound: str
    base_time: float
    alpha: float
    max_laps: float
    r_squared: float
    n_samples: int


@dataclass
class PooledDegradationResult:
    r_squared: float
    r_squared_oos: float | None
    track_evolution_per_lap: float
    compounds: dict[str, CompoundFit]
    fuel_effect_seconds_per_kg: float
    total_fuel_kg: float
    n_samples: int
    n_drivers: int
    driver_offsets: dict[str, float]
    intercept_centered: float
    warnings: list[str] = None
    year_offsets: dict[int, float] = field(default_factory=dict)
    n_years: int = 1
    year_reference: int | None = None


def fit_compound_degradation(laps: pd.DataFrame, compound_name: str) -> CompoundFit:
    sub = laps[laps["Compound"] == compound_name].copy()
    sub = sub.dropna(subset=["TyreLife", "LapTime_seconds"])
    if len(sub) < 5:
        raise ValueError(f"Not enough data for compound {compound_name}: {len(sub)} laps")

    x = sub["TyreLife"].values.astype(float)
    y = np.log(sub["LapTime_seconds"].values)

    A = np.vstack([np.ones_like(x), x]).T
    coeffs, residuals, rank, s = np.linalg.lstsq(A, y, rcond=None)

    base_time = float(np.exp(coeffs[0]))
    alpha = float(coeffs[1])

    y_pred = np.exp(A @ coeffs)
    ss_res = np.sum((sub["LapTime_seconds"].values - y_pred) ** 2)
    ss_tot = np.sum((sub["LapTime_seconds"].values - np.mean(sub["LapTime_seconds"].values)) ** 2)
    r_squared = 1 - ss_res / ss_tot

    return CompoundFit(
        compound=compound_name,
        base_time=base_time,
        alpha=alpha,
        max_laps=float(x.max()),
        r_squared=r_squared,
        n_samples=len(sub),
    )


def _isotonic_positive(xs: list[float]) -> list[float]:
    """Project xs onto the non-decreasing cone (L2) via pool-adjacent-violators.

    Returns a monotone sequence minimizing squared error w.r.t. xs. The overall
    level is preserved by re-centering to the input mean, so compound base times
    keep a comparable race-pace level while respecting SOFT <= MEDIUM <= HARD.
    """
    blocks = [[float(v)] for v in xs]
    changed = True
    while changed:
        changed = False
        for i in range(len(blocks) - 1):
            if sum(blocks[i]) / len(blocks[i]) > sum(blocks[i + 1]) / len(blocks[i + 1]):
                blocks[i].extend(blocks[i + 1])
                del blocks[i + 1]
                changed = True
                break
    projected = []
    for b in blocks:
        mean = sum(b) / len(b)
        projected.extend([mean] * len(b))
    mean_in = sum(xs) / len(xs)
    mean_out = sum(projected) / len(projected)
    return [v + (mean_in - mean_out) for v in projected]


def _design_matrix(
    laps: pd.DataFrame,
    fuel_effect: float,
    initial_fuel: float,
) -> tuple[np.ndarray, np.ndarray, int, list, int, float]:
    """Build the pooled design matrix and fuel-corrected target.

    Returns (X, y, base_cols, drivers, total_laps, fuel_per_lap, year_list).
    """
    total_laps = int(laps["LapNumber"].max())
    fuel_per_lap = initial_fuel / total_laps
    fuel_load = np.maximum(0, initial_fuel - fuel_per_lap * (laps["LapNumber"] - 1))
    lap_time_fc = laps["LapTime_seconds"].values - fuel_effect * fuel_load.values

    n = len(laps)
    is_med = (laps["Compound"] == "MEDIUM").values.astype(float)
    is_hard = (laps["Compound"] == "HARD").values.astype(float)
    tl = laps["TyreLife"].values.astype(float)
    ln = laps["LapNumber"].values.astype(float) - 1.0

    cols = [
        np.ones(n),
        ln,
        is_med,
        is_hard,
        (laps["Compound"] == "SOFT").values.astype(float) * tl,
        is_med * tl,
        is_hard * tl,
    ]
    year_list = []
    year_reference = None
    years_sorted = None
    if "year" in laps.columns:
        years_sorted = sorted(laps["year"].dropna().unique())
        if len(years_sorted) >= 2:
            year_reference = years_sorted[-1]
            year_list = years_sorted[:-1]
    for y in year_list:
        cols.append((laps["year"] == y).values.astype(float))
    base_cols = len(cols)

    drivers = sorted(laps["Driver"].unique())
    for d in drivers[1:]:
        cols.append((laps["Driver"] == d).values.astype(float))

    X = np.column_stack(cols)
    y = lap_time_fc
    return X, y, base_cols, drivers, total_laps, fuel_per_lap, year_list


def _crossval_r_squared(
    laps: pd.DataFrame,
    fuel_effect: float,
    initial_fuel: float,
    n_folds: int = 5,
    seed: int = 42,
) -> float | None:
    """Out-of-sample R² via stratified k-fold CV on Driver.

    Each fold leaves a disjoint set of drivers out, so the fit cannot lean on the
    driver dummies of seen drivers. The year dummies and degradation/intercept
    terms are re-fit per fold. Returns None when the sample is too small for CV.
    """
    rng = np.random.default_rng(seed)
    drivers = sorted(laps["Driver"].unique())
    if len(drivers) < n_folds or len(laps) < n_folds:
        return None
    driver_counts = laps["Driver"].value_counts()
    order = sorted(drivers, key=lambda d: driver_counts[d], reverse=True)
    rng.shuffle(order)
    fold_of_driver = {}
    for i, d in enumerate(order):
        fold_of_driver[d] = i % n_folds
    fold = laps["Driver"].map(fold_of_driver).values

    fuel_per_lap = initial_fuel / int(laps["LapNumber"].max())
    y_mean = float(laps["LapTime_seconds"].mean())
    ss_res = 0.0
    ss_tot = float(np.sum((laps["LapTime_seconds"].values - y_mean) ** 2))

    def _fit_predict(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        X_tr, y_tr, *_, tr_drivers, _, _, _ = _design_matrix(tr, fuel_effect, initial_fuel)
        coeffs = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]

        va_fuel_load = np.maximum(
            0, initial_fuel - fuel_per_lap * (va["LapNumber"] - 1)
        )
        is_med = (va["Compound"] == "MEDIUM").values.astype(float)
        is_hard = (va["Compound"] == "HARD").values.astype(float)
        tl = va["TyreLife"].values.astype(float)
        ln = va["LapNumber"].values.astype(float) - 1.0
        cols = [np.ones(len(va)), ln, is_med, is_hard,
                (va["Compound"] == "SOFT").values.astype(float) * tl,
                is_med * tl, is_hard * tl]
        if "year" in laps.columns:
            years_sorted = sorted(laps["year"].dropna().unique())
            for yy in years_sorted[:-1]:
                cols.append((va["year"] == yy).values.astype(float))
        tr_driver_set = set(tr_drivers)
        for d in tr_drivers[1:]:
            cols.append((va["Driver"] == d).values.astype(float))
        X_va = np.column_stack(cols)
        return X_va @ coeffs

    for k in range(n_folds):
        tr = laps[fold != k]
        va = laps[fold == k]
        if len(tr) == 0 or len(va) == 0:
            continue
        y_pred = _fit_predict(tr, va)
        va_fuel_load = np.maximum(
            0, initial_fuel - fuel_per_lap * (va["LapNumber"] - 1)
        )
        y_va = (va["LapTime_seconds"] - fuel_effect * va_fuel_load).values
        ss_res += float(np.sum((y_va - y_pred) ** 2))
    if ss_tot <= 0:
        return None
    return 1.0 - ss_res / ss_tot


def fit_degradation_pooled(
    laps: pd.DataFrame,
    fuel_effect: float = FUEL_EFFECT_DEFAULT,
    initial_fuel: float = INITIAL_FUEL_DEFAULT,
) -> PooledDegradationResult:
    laps = laps[laps["Compound"].isin(["SOFT", "MEDIUM", "HARD"])].copy()
    laps = laps.dropna(subset=["LapNumber", "TyreLife", "LapTime_seconds"]).copy()

    if len(laps) == 0:
        raise ValueError(
            "No dry compound data (SOFT/MEDIUM/HARD) found. "
            "The session may have been fully wet (INTERMEDIATE/WET only)."
        )

    X, y, base_cols, drivers, total_laps, fuel_per_lap, year_list = _design_matrix(laps, fuel_effect, initial_fuel)
    if "year" in laps.columns:
        years_sorted = sorted(laps["year"].dropna().unique())
        year_reference = years_sorted[-1] if len(years_sorted) >= 2 else None
    else:
        years_sorted = None
        year_reference = None

    coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
    y_pred = X @ coeffs
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - ss_res / ss_tot
    r_squared_oos = _crossval_r_squared(laps, fuel_effect, initial_fuel)

    evolution = float(coeffs[1])
    med_delta = float(coeffs[2])
    hard_delta = float(coeffs[3])
    soft_deg = float(coeffs[4])
    med_deg = float(coeffs[5])
    hard_deg = float(coeffs[6])
    year_offsets = {y: float(coeffs[7 + i]) for i, y in enumerate(year_list)}

    coeffs_list = coeffs.tolist()
    driver_dummy_start = base_cols
    driver_offsets_list = coeffs_list[driver_dummy_start:]
    driver_offsets = {d: float(coeffs_list[driver_dummy_start + i]) for i, d in enumerate(drivers[1:])}
    driver_deviations = np.array([0.0] + driver_offsets_list)
    mean_deviation = float(np.mean(driver_deviations))
    intercept_centered = float(coeffs[0]) + mean_deviation

    warnings_list = []
    compounds = {}
    raw_base_times = [
        intercept_centered,
        intercept_centered + med_delta,
        intercept_centered + hard_delta,
    ]
    iso_base_times = _isotonic_positive(raw_base_times)
    iso_by_name = {"SOFT": iso_base_times[0], "MEDIUM": iso_base_times[1], "HARD": iso_base_times[2]}
    for name in ["SOFT", "MEDIUM", "HARD"]:
        sub = laps[laps["Compound"] == name]
        if name == "SOFT":
            delta = 0.0
            deg = soft_deg
        elif name == "MEDIUM":
            delta = iso_by_name["MEDIUM"] - iso_by_name["SOFT"]
            deg = med_deg
        else:
            delta = iso_by_name["HARD"] - iso_by_name["SOFT"]
            deg = hard_deg

        n_compound = len(sub)
        if n_compound < 5:
            warnings_list.append(
                f"{name}: only {n_compound} samples, setting degradation to 0"
            )
            deg = 0.0

        deg = max(deg, 0.0)

        base_time_for_compound = iso_by_name["SOFT"] + delta
        alpha_for_compound = deg / base_time_for_compound if base_time_for_compound > 0 else 0.0

        compounds[name] = CompoundFit(
            compound=name,
            base_time=base_time_for_compound,
            alpha=max(alpha_for_compound, 0.0),
            max_laps=float(sub["TyreLife"].max()) if n_compound > 0 else 0.0,
            r_squared=r_squared,
            n_samples=n_compound,
        )

    return PooledDegradationResult(
        r_squared=r_squared,
        r_squared_oos=r_squared_oos,
        track_evolution_per_lap=evolution,
        compounds=compounds,
        fuel_effect_seconds_per_kg=fuel_effect,
        total_fuel_kg=initial_fuel,
        n_samples=len(laps),
        n_drivers=len(drivers),
        driver_offsets=driver_offsets,
        intercept_centered=intercept_centered,
        warnings=warnings_list,
        year_offsets=year_offsets,
        n_years=len(years_sorted) if years_sorted is not None else 1,
        year_reference=year_reference,
    )


def fit_wet_compounds(laps: pd.DataFrame) -> dict[str, CompoundFit]:
    result = {}
    for name in ["INTERMEDIATE", "WET"]:
        sub = laps[laps["Compound"] == name]
        sub = sub.dropna(subset=["TyreLife", "LapTime_seconds"])
        n = len(sub)
        if n < 5:
            result[name] = CompoundFit(
                compound=name,
                base_time=80.0,
                alpha=0.0,
                max_laps=float(sub["TyreLife"].max()) if n > 0 else 0.0,
                r_squared=0.0,
                n_samples=n,
            )
            continue
        try:
            fit = fit_compound_degradation(laps, name)
            result[name] = CompoundFit(
                compound=name,
                base_time=fit.base_time,
                alpha=fit.alpha,
                max_laps=fit.max_laps,
                r_squared=fit.r_squared,
                n_samples=n,
            )
        except ValueError:
            result[name] = CompoundFit(
                compound=name,
                base_time=80.0,
                alpha=0.0,
                max_laps=float(sub["TyreLife"].max()) if n > 0 else 0.0,
                r_squared=0.0,
                n_samples=n,
            )
    return result