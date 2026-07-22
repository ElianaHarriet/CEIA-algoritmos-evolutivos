import numpy as np
import pandas as pd
from src.degradation import fit_compound_degradation, fit_degradation_pooled, CompoundFit, PooledDegradationResult


def test_fit_compound_degradation_linear():
    """Linear degradation fits correctly: recovers delta and slope."""
    np.random.seed(42)
    tyre_life = np.arange(1, 31, dtype=float)
    true_delta = 0.5
    true_slope = 0.1
    noise = np.random.normal(0, 0.02, size=len(tyre_life))
    lap_time = 80.0 + true_delta + true_slope * tyre_life + noise

    df = pd.DataFrame({
        "Compound": ["SOFT"] * len(tyre_life),
        "TyreLife": tyre_life,
        "LapTime_seconds": lap_time,
    })
    result = fit_compound_degradation(df, compound_name="SOFT")
    assert isinstance(result, CompoundFit)
    assert result.compound == "SOFT"
    # delta is the full intercept (base_lap_time + compound_delta)
    assert abs(result.delta - (80.0 + true_delta)) < 0.05
    assert abs(result.degradation - true_slope) < 0.02
    assert result.max_laps == 30.0
    assert result.r_squared > 0.95


def test_fit_compound_degradation_too_few_samples():
    """Raises ValueError when fewer than 5 samples."""
    df = pd.DataFrame({
        "Compound": ["HARD", "HARD"],
        "TyreLife": [1.0, 2.0],
        "LapTime_seconds": [80.0, 81.0],
    })
    try:
        fit_compound_degradation(df, compound_name="HARD")
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "Not enough data" in str(e)


def test_fit_compound_degradation_filters_by_compound():
    """Only laps matching the requested compound are used."""
    df = pd.DataFrame({
        "Compound": ["SOFT"] * 10 + ["MEDIUM"] * 10,
        "TyreLife": list(range(1, 11)) + list(range(1, 11)),
        "LapTime_seconds": [82.0 + 0.1 * i for i in range(1, 11)]
                         + [83.0 + 0.08 * i for i in range(1, 11)],
    })
    result = fit_compound_degradation(df, compound_name="MEDIUM")
    assert result.compound == "MEDIUM"
    assert result.n_samples == 10


def test_fit_degradation_pooled_recovers_parameters():
    """Pooled model recovers true degradation and evolution parameters."""
    np.random.seed(42)
    n_drivers = 3
    n_laps = 66
    drivers = [str(i) for i in range(n_drivers)]

    true_evolution = -0.01
    true_fuel_effect = 0.03
    true_initial_fuel = 110.0
    true_deg = {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03}
    true_delta_med = 0.3
    true_delta_hard = 0.8
    driver_offsets = {"0": 0.0, "1": 0.2, "2": -0.3}
    base_lap = 80.0
    fuel_per_lap = true_initial_fuel / n_laps

    # Different stint strategies per driver to break TyreLife/LapNumber collinearity
    strategies = {
        "0": [(1, 24, "SOFT"), (25, 49, "MEDIUM"), (50, 66, "HARD")],
        "1": [(1, 22, "MEDIUM"), (23, 48, "SOFT"), (49, 66, "HARD")],
        "2": [(1, 26, "HARD"), (27, 51, "SOFT"), (52, 66, "MEDIUM")],
    }

    rows = []
    for d in drivers:
        for start_lap, end_lap, comp in strategies[d]:
            for lap in range(start_lap, end_lap + 1):
                laps_on_tire = lap - start_lap + 1
                fuel_load = max(0, true_initial_fuel - fuel_per_lap * (lap - 1))
                delta_c = 0.0 if comp == "SOFT" else (true_delta_med if comp == "MEDIUM" else true_delta_hard)
                deg_c = true_deg[comp]

                lt = (base_lap + delta_c + driver_offsets[d]
                      + deg_c * laps_on_tire
                      + true_evolution * lap
                      + true_fuel_effect * fuel_load
                      + np.random.normal(0, 0.05))

                rows.append({
                    "Driver": d,
                    "Compound": comp,
                    "LapNumber": lap,
                    "TyreLife": laps_on_tire,
                    "LapTime_seconds": lt,
                    "IsAccurate": True,
                    "Deleted": False,
                    "TrackStatus": "1",
                })

    df = pd.DataFrame(rows)
    result = fit_degradation_pooled(df)

    assert result.r_squared > 0.8
    assert abs(result.track_evolution_per_lap - true_evolution) < 0.005
    assert result.fuel_effect_seconds_per_kg == true_fuel_effect
    assert abs(result.compounds["SOFT"].degradation - true_deg["SOFT"]) < 0.02
    assert abs(result.compounds["MEDIUM"].degradation - true_deg["MEDIUM"]) < 0.02
    assert abs(result.compounds["HARD"].degradation - true_deg["HARD"]) < 0.02
    assert result.n_drivers == n_drivers
    assert len(result.driver_offsets) == n_drivers - 1
    assert isinstance(result.intercept_centered, float)
    assert result.compounds["SOFT"].n_samples > 0
