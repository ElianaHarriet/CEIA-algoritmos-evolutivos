from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class CompoundFit:
    compound: str
    delta: float
    degradation: float
    max_laps: float
    r_squared: float
    n_samples: int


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
