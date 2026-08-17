import pytest
import numpy as np
import pandas as pd
from src.degradation import fit_compound_degradation, fit_degradation_pooled, fit_wet_compounds, CompoundFit, PooledDegradationResult, _isotonic_positive


def test_isotonic_preserves_ordered():
    xs = [80.0, 80.3, 80.8]
    out = _isotonic_positive(xs)
    assert out == pytest.approx(xs)


def test_isotonic_pools_inverted_pair():
    xs = [80.5, 80.0, 81.0]
    out = _isotonic_positive(xs)
    assert out[0] == pytest.approx(out[1])
    assert out[1] <= out[2]


def test_isotonic_pools_full_inversion_to_mean():
    xs = [82.0, 80.5, 80.0]
    out = _isotonic_positive(xs)
    assert out == pytest.approx([np.mean(xs)] * 3)


def test_isotonic_preserves_mean():
    xs = [82.0, 80.5, 80.0]
    out = _isotonic_positive(xs)
    assert sum(out) == pytest.approx(sum(xs))


def test_pooled_output_monotone_on_inverted_data():
    """Even when SOFT is systematically slower than MEDIUM/HARD in the data,
    the pooled fit returns physically ordered base_times (SOFT <= MEDIUM <= HARD)."""
    deg = {"SOFT": 0.03, "MEDIUM": 0.04, "HARD": 0.05}
    drivers = {"A": 0.2, "B": -0.2}
    df = _gen_year_laps(80.0, drivers,
                        [(1, 22, "SOFT"), (23, 44, "MEDIUM"), (45, 66, "HARD")],
                        {"SOFT": 0.0, "MEDIUM": 0.0, "HARD": 0.0}, seed=7)
    df.loc[df["Compound"] == "SOFT", "LapTime_seconds"] += 1.5
    result = fit_degradation_pooled(df)
    s, m, h = result.compounds["SOFT"], result.compounds["MEDIUM"], result.compounds["HARD"]
    assert s.base_time <= m.base_time <= h.base_time


def test_fit_compound_degradation_exponential():
    """Exponential degradation fit recovers base_time and alpha."""
    np.random.seed(42)
    tyre_life = np.arange(1, 31, dtype=float)
    true_base_time = 80.0
    true_alpha = 0.05
    noise = np.random.normal(0, 0.02, size=len(tyre_life))
    lap_time = true_base_time * np.exp(true_alpha * tyre_life) + noise

    df = pd.DataFrame({
        "Compound": ["SOFT"] * len(tyre_life),
        "TyreLife": tyre_life,
        "LapTime_seconds": lap_time,
    })
    result = fit_compound_degradation(df, compound_name="SOFT")
    assert isinstance(result, CompoundFit)
    assert result.compound == "SOFT"
    assert abs(result.base_time - true_base_time) < 0.5
    assert abs(result.alpha - true_alpha) < 0.005
    assert result.max_laps == 30.0
    assert result.r_squared > 0.95


def test_fit_compound_degradation_linear():
    """Exponential fit on linear-ish data recovers base_time and alpha."""
    np.random.seed(42)
    tyre_life = np.arange(1, 31, dtype=float)
    noise = np.random.normal(0, 0.02, size=len(tyre_life))
    lap_time = 81.0 + 0.1 * tyre_life + noise

    df = pd.DataFrame({
        "Compound": ["SOFT"] * len(tyre_life),
        "TyreLife": tyre_life,
        "LapTime_seconds": lap_time,
    })
    result = fit_compound_degradation(df, compound_name="SOFT")
    assert isinstance(result, CompoundFit)
    assert result.compound == "SOFT"
    assert result.base_time > 0
    assert result.alpha > 0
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


def test_fit_compound_degradation_ignores_nan_rows():
    """NaN lap times/tyre life are dropped before fitting."""
    df = pd.DataFrame({
        "Compound": ["HARD"] * 12,
        "TyreLife": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, np.nan, np.nan],
        "LapTime_seconds": [80.0 + 0.1 * i for i in range(1, 11)] + [np.nan, np.nan],
    })
    result = fit_compound_degradation(df, compound_name="HARD")
    assert result.n_samples == 10
    assert result.base_time > 0


def test_fit_degradation_pooled_ignores_nan_rows():
    """Pooled fit drops NaN rows instead of producing NaN coefficients."""
    rows = []
    for lap in range(1, 67):
        rows.append({
            "Driver": "0",
            "Compound": "SOFT",
            "LapNumber": lap,
            "TyreLife": lap,
            "LapTime_seconds": 80.0 + 0.05 * lap if lap % 5 else np.nan,
        })
    df = pd.DataFrame(rows)
    result = fit_degradation_pooled(df)
    assert np.isfinite(result.track_evolution_per_lap)
    assert np.isfinite(result.compounds["SOFT"].base_time)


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
    soft = result.compounds["SOFT"]
    med = result.compounds["MEDIUM"]
    hard = result.compounds["HARD"]
    assert abs(soft.base_time - base_lap) < 0.1
    assert abs(med.base_time - (base_lap + true_delta_med)) < 0.1
    assert abs(hard.base_time - (base_lap + true_delta_hard)) < 0.1
    assert soft.alpha > 0
    assert med.alpha > 0
    assert hard.alpha > 0
    assert result.n_drivers == n_drivers
    assert len(result.driver_offsets) == n_drivers - 1
    assert isinstance(result.intercept_centered, float)
    assert result.compounds["SOFT"].n_samples > 0


def test_fit_degradation_pooled_clamps_negative():
    """Negative degradation produces alpha >= 0."""
    df = pd.DataFrame({
        "Driver": ["VER"] * 20 + ["HAM"] * 20,
        "Compound": ["SOFT"] * 20 + ["SOFT"] * 20,
        "LapNumber": list(range(1, 21)) + list(range(1, 21)),
        "TyreLife": list(range(1, 21)) + list(range(1, 21)),
        "LapTime_seconds": [
            80.0 - 0.1 * i + np.random.normal(0, 0.05) for i in range(1, 21)
        ] + [
            81.0 - 0.1 * i + np.random.normal(0, 0.05) for i in range(1, 21)
        ],
        "IsAccurate": [True] * 40,
        "Deleted": [False] * 40,
        "TrackStatus": ["1"] * 40,
    })
    result = fit_degradation_pooled(df)
    for name in ["SOFT", "MEDIUM", "HARD"]:
        assert result.compounds[name].alpha >= 0.0


def test_fit_degradation_pooled_warns_low_samples():
    """Warning issued when a compound has < 5 samples."""
    np.random.seed(42)
    n_laps = 66
    fuel_per_lap = 110.0 / n_laps
    rows = []
    for d in ["VER", "HAM"]:
        for lap in range(1, n_laps + 1):
            if lap < 20:
                comp = "SOFT"
                tl = lap
            elif lap < 30:
                comp = "SOFT" if d == "VER" else "SOFT"
                tl = lap - 19
            elif lap < 60:
                comp = "MEDIUM"
                tl = lap - 29
            else:
                comp = "SOFT" if np.random.random() < 0.1 else "MEDIUM"
                tl = lap - 59
            fuel_load = max(0, 110.0 - fuel_per_lap * (lap - 1))
            lt = 80.0 + 0.08 * tl + (-0.01) * lap + 0.03 * fuel_load + np.random.normal(0, 0.05)
            rows.append({
                "Driver": d, "Compound": comp,
                "LapNumber": lap, "TyreLife": tl,
                "LapTime_seconds": lt,
                "IsAccurate": True, "Deleted": False, "TrackStatus": "1",
            })
    df = pd.DataFrame(rows)
    df = df[~((df["Compound"] == "HARD"))]
    extra = pd.DataFrame({
        "Driver": ["VER"] * 3, "Compound": ["HARD"] * 3,
        "LapNumber": [30.0, 31.0, 32.0],
        "TyreLife": [1.0, 2.0, 3.0],
        "LapTime_seconds": [84.0, 84.2, 83.9],
        "IsAccurate": [True] * 3, "Deleted": [False] * 3, "TrackStatus": ["1"] * 3,
    })
    df = pd.concat([df, extra], ignore_index=True)
    result = fit_degradation_pooled(df)
    assert result.compounds["HARD"].n_samples == 3
    assert result.compounds["HARD"].alpha == 0.0
    assert result.warnings is not None
    assert any("HARD" in w for w in result.warnings)


def test_fit_degradation_pooled_zero_samples_compound():
    """Compound with 0 samples gets alpha=0 and max_laps=0."""
    df = pd.DataFrame({
        "Driver": ["VER"] * 50 + ["HAM"] * 50,
        "Compound": (["SOFT"] * 30 + ["HARD"] * 70),
        "LapNumber": list(range(1, 31)) + list(range(1, 71)),
        "TyreLife": list(range(1, 31)) + list(range(1, 71)),
        "LapTime_seconds": (
            [82.0 + 0.1 * i for i in range(1, 31)]
            + [85.0 + 0.05 * i for i in range(1, 71)]
        ),
        "IsAccurate": [True] * 100,
        "Deleted": [False] * 100,
        "TrackStatus": ["1"] * 100,
    })
    result = fit_degradation_pooled(df)
    assert result.compounds["MEDIUM"].alpha == 0.0
    assert result.compounds["MEDIUM"].max_laps == 0.0
    assert result.compounds["MEDIUM"].n_samples == 0
    assert result.warnings is not None
    assert any("MEDIUM" in w for w in result.warnings)


def test_fit_degradation_pooled_empty_raises():
    """Fully wet session with no dry compounds raises ValueError."""
    df = pd.DataFrame({
        "Driver": ["VER"] * 10,
        "Compound": ["INTERMEDIATE"] * 10,
        "LapNumber": list(range(1, 11)),
        "TyreLife": list(range(1, 11)),
        "LapTime_seconds": [90.0 + i * 0.1 for i in range(10)],
        "IsAccurate": [True] * 10,
        "Deleted": [False] * 10,
        "TrackStatus": ["1"] * 10,
    })
    with pytest.raises(ValueError, match="No dry compound"):
        fit_degradation_pooled(df)


def test_fit_wet_compounds_returns_both():
    df = pd.DataFrame({
        "Driver": ["VER"] * 20,
        "Compound": (["INTERMEDIATE"] * 10 + ["WET"] * 10),
        "LapNumber": list(range(1, 21)),
        "TyreLife": list(range(1, 21)),
        "LapTime_seconds": [90.0 + i * 0.1 for i in range(20)],
        "IsAccurate": [True] * 20,
        "Deleted": [False] * 20,
        "TrackStatus": ["1"] * 20,
    })
    result = fit_wet_compounds(df)
    assert "INTERMEDIATE" in result
    assert "WET" in result


def test_fit_wet_compounds_fallback_low_samples():
    df = pd.DataFrame({
        "Driver": ["VER"] * 3,
        "Compound": ["WET"] * 3,
        "LapNumber": [1.0, 2.0, 3.0],
        "TyreLife": [1.0, 2.0, 3.0],
        "LapTime_seconds": [95.0, 96.0, 97.0],
        "IsAccurate": [True] * 3,
        "Deleted": [False] * 3,
        "TrackStatus": ["1"] * 3,
    })
    result = fit_wet_compounds(df)
    assert result["WET"].alpha == 0.0
    assert result["WET"].n_samples == 3


def _gen_year_laps(base, offset_driver, schedule, deg, n_laps=66, seed=42):
    """Clean race-like lap table for one year (fuel + deg + noise)."""
    rng = np.random.default_rng(seed)
    rows = []
    fuel_per_lap = 110.0 / n_laps
    delta = {"SOFT": 0.0, "MEDIUM": 0.3, "HARD": 0.8}
    for d, off in offset_driver.items():
        for s, e, comp in schedule:
            for lap in range(s, e + 1):
                tl = lap - s + 1
                fuel_load = max(0.0, 110.0 - fuel_per_lap * (lap - 1))
                lt = (base + delta[comp] + off + deg[comp] * tl
                      + 0.03 * fuel_load + rng.normal(0, 0.05))
                rows.append({
                    "Driver": d, "Compound": comp, "LapNumber": lap,
                    "TyreLife": tl, "LapTime_seconds": lt,
                    "IsAccurate": True, "Deleted": False, "TrackStatus": "1",
                })
    return pd.DataFrame(rows)


def test_pooled_year_effects_fix_compound_ordering():
    """A slow year dominated by SOFT would invert ordering; year effects recover it."""
    deg = {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03}
    drivers = {"A": 0.2, "B": -0.2}
    slow = _gen_year_laps(85.0, drivers,
                          [(1, 30, "SOFT"), (31, 66, "MEDIUM")], deg, seed=1)
    fast = _gen_year_laps(80.0, drivers,
                          [(1, 33, "MEDIUM"), (34, 66, "HARD")], deg, seed=2)
    slow["year"] = 2022
    fast["year"] = 2023
    df = pd.concat([slow, fast], ignore_index=True)

    result = fit_degradation_pooled(df)
    s, m, h = result.compounds["SOFT"], result.compounds["MEDIUM"], result.compounds["HARD"]
    assert s.base_time < m.base_time < h.base_time
    assert s.alpha > m.alpha > h.alpha
    assert result.n_years == 2
    assert result.year_reference == 2023
    assert result.year_offsets[2022] > 1.0
    assert abs(m.base_time - 80.3) < 0.4


def test_pooled_single_year_ignores_year_column():
    """One distinct year -> no year dummies, plain pooled fit unchanged."""
    df = _gen_year_laps(80.0, {"A": 0.2, "B": -0.2},
                        [(1, 24, "SOFT"), (25, 48, "MEDIUM"), (49, 66, "HARD")],
                        {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03}, seed=3)
    df["year"] = 2024
    result = fit_degradation_pooled(df)
    assert result.n_years == 1
    s, m, h = result.compounds["SOFT"], result.compounds["MEDIUM"], result.compounds["HARD"]
    assert abs(s.base_time - 80.0) < 0.3
    assert m.base_time < h.base_time


def test_pooled_year_effects_recover_true_bases():
    """With year dummies, compound bases recovered at the reference-year level."""
    deg = {"SOFT": 0.06, "MEDIUM": 0.04, "HARD": 0.02}
    drivers = {"A": 0.2, "B": -0.2}
    y2022 = _gen_year_laps(84.0, drivers, [(1, 33, "SOFT"), (34, 66, "MEDIUM")], deg, seed=4)
    y2023 = _gen_year_laps(81.0, drivers, [(1, 33, "MEDIUM"), (34, 66, "HARD")], deg, seed=5)
    y2024 = _gen_year_laps(80.0, drivers, [(1, 33, "SOFT"), (34, 66, "HARD")], deg, seed=6)
    for df_, y in [(y2022, 2022), (y2023, 2023), (y2024, 2024)]:
        df_["year"] = y
    df = pd.concat([y2022, y2023, y2024], ignore_index=True)

    result = fit_degradation_pooled(df)
    s, m, h = result.compounds["SOFT"], result.compounds["MEDIUM"], result.compounds["HARD"]
    assert s.base_time < m.base_time < h.base_time
    assert abs(s.base_time - 80.0) < 0.3
    assert abs(m.base_time - 80.3) < 0.3
    assert abs(h.base_time - 80.8) < 0.3


def test_fit_wet_compounds_zero_samples():
    df = pd.DataFrame({
        "Driver": ["VER"] * 5,
        "Compound": ["SOFT"] * 5,
        "LapNumber": list(range(1, 6)),
        "TyreLife": list(range(1, 6)),
        "LapTime_seconds": [80.0 + i * 0.1 for i in range(5)],
        "IsAccurate": [True] * 5,
        "Deleted": [False] * 5,
        "TrackStatus": ["1"] * 5,
    })
    result = fit_wet_compounds(df)
    assert result["INTERMEDIATE"].n_samples == 0
    assert result["INTERMEDIATE"].max_laps == 0.0
    assert result["WET"].n_samples == 0


def test_pooled_reports_out_of_sample_r_squared():
    """Pooled fit exposes an honest CV R² on unseen drivers."""
    df = _gen_year_laps(80.0, {"A": 0.2, "B": -0.2, "C": 0.1, "D": -0.1, "E": 0.15},
                        [(1, 24, "SOFT"), (25, 48, "MEDIUM"), (49, 66, "HARD")],
                        {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03})
    for d in ["F", "G", "H", "I", "J"]:
        df2 = _gen_year_laps(80.0, {d: 0.0},
                             [(1, 22, "MEDIUM"), (23, 44, "SOFT"), (45, 66, "HARD")],
                             {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03}, seed=42 + df["Driver"].nunique())
        df = pd.concat([df, df2], ignore_index=True)
    result = fit_degradation_pooled(df)
    assert result.r_squared > 0.5
    assert result.r_squared_oos is not None
    assert 0.0 < result.r_squared_oos <= result.r_squared


def test_pooled_r_squared_oos_none_on_tiny_sample():
    """CV returns None when fewer drivers than folds."""
    df = _gen_year_laps(80.0, {"A": 0.0, "B": 0.0},
                        [(1, 33, "SOFT"), (34, 66, "MEDIUM")],
                        {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03})
    result = fit_degradation_pooled(df)
    assert result.r_squared_oos is None