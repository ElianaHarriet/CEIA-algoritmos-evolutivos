import numpy as np
import pandas as pd
from src.degradation import fit_compound_degradation, CompoundFit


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
