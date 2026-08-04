import pandas as pd
import numpy as np
import fastf1

from src.circuit_profile import CircuitProfile, CompoundParams, WeatherMatrix
from src.degradation import fit_degradation_pooled, fit_wet_compounds
from src.pit_loss import extract_pit_loss
from src.weather_model import build_weather_transition_matrix


FUEL_EFFECT = 0.03
INITIAL_FUEL = 110.0

CIRCUIT_ALIASES = {
    "Spa": "Belgium",
    "Francorchamps": "Belgium",
    "Interlagos": "Brazil",
    "Imola": "Emilia Romagna",
    "Nürburgring": "Eifel",
    "Portimão": "Portugal",
    "Algarve": "Portugal",
    "Istanbul": "Turkey",
    "Losail": "Qatar",
}


def resolve_circuit_name(name: str) -> str:
    official = CIRCUIT_ALIASES.get(name, name)
    if official != name:
        import warnings
        warnings.warn(f"Circuit alias '{name}' → '{official}'")
    return official


def _lap_time_to_seconds(lt) -> float:
    if hasattr(lt, "total_seconds"):
        return lt.total_seconds()
    try:
        return float(lt / np.timedelta64(1, "s"))
    except (TypeError, ValueError):
        try:
            return float(lt)
        except (TypeError, ValueError):
            return float("nan")


def _load_session(year: int, circuit: str):
    circuit = resolve_circuit_name(circuit)
    session = fastf1.get_session(year, circuit, "R")
    session.load(telemetry=False, weather=True)
    laps = session.laps.copy()
    laps["LapTime_seconds"] = laps["LapTime"].apply(_lap_time_to_seconds)
    laps = laps[laps["LapTime_seconds"].notna()]
    if "Deleted" in laps.columns:
        laps = laps[laps["Deleted"] != True]
    return laps, session.weather_data


def extract_circuit_profile(
    circuit_name: str,
    years: int | list[int],
) -> CircuitProfile:
    if isinstance(years, int):
        years = [years]
    all_laps = []
    all_weather = []

    for year in years:
        laps, weather = _load_session(year, circuit_name)
        laps = laps.copy()
        laps["year"] = year
        all_laps.append(laps)
        all_weather.append(weather)

    laps = pd.concat(all_laps, ignore_index=True)

    laps_clean = laps.copy()
    for col in ["IsAccurate", "TrackStatus"]:
        if col not in laps_clean.columns:
            laps_clean[col] = True if col == "IsAccurate" else "1"
    laps_clean = laps_clean[(laps_clean["IsAccurate"] == True) & (laps_clean["TrackStatus"] == "1")]
    if len(laps_clean) < 10:
        laps_clean = laps

    try:
        pooled = fit_degradation_pooled(laps_clean, fuel_effect=FUEL_EFFECT, initial_fuel=INITIAL_FUEL)
    except ValueError as e:
        raise ValueError(
            f"Cannot extract profile for {circuit_name} {years}: {e}"
        ) from e

    if pooled.warnings:
        import warnings as wrn
        for w in pooled.warnings:
            wrn.warn(f"PooledDegradation: {w}")

    base_lap_time = (
        pooled.intercept_centered
        + FUEL_EFFECT * INITIAL_FUEL
        + pooled.track_evolution_per_lap
    )

    compounds = {}
    for name in ["SOFT", "MEDIUM", "HARD"]:
        cf = pooled.compounds[name]
        compounds[name] = CompoundParams(
            base_time=cf.base_time,
            alpha=max(cf.alpha, 0.0),
            max_laps=cf.max_laps,
            r_squared=cf.r_squared,
            n_samples=cf.n_samples,
        )

    pit_loss = extract_pit_loss(laps)

    if len(all_weather) > 1:
        matrices = [build_weather_transition_matrix(yw) for yw in all_weather]
        ref_states = matrices[0].states
        if all(m.states == ref_states for m in matrices):
            n = len(ref_states)
            total_laps_w = sum(len(yw) for yw in all_weather)
            avg_probs = [[0.0] * n for _ in range(n)]
            avg_dry = 0.0
            for wm, yw in zip(matrices, all_weather):
                w = len(yw) / total_laps_w
                for i in range(n):
                    for j in range(n):
                        avg_probs[i][j] += wm.transition_probs[i][j] * w
                avg_dry += wm.dry_ratio * w
            weather_matrix = WeatherMatrix(states=ref_states, transition_probs=avg_probs, dry_ratio=avg_dry)
        else:
            weather = pd.concat(all_weather, ignore_index=True)
            weather_matrix = build_weather_transition_matrix(weather)
    else:
        weather_matrix = build_weather_transition_matrix(all_weather[0])

    total_laps = int(laps["LapNumber"].max())

    wet_fits = fit_wet_compounds(laps)
    wet_compounds = {}
    for name in ["INTERMEDIATE", "WET"]:
        wf = wet_fits[name]
        wet_compounds[name] = CompoundParams(
            base_time=wf.base_time,
            alpha=max(wf.alpha, 0.0),
            max_laps=wf.max_laps,
            r_squared=wf.r_squared,
            n_samples=wf.n_samples,
        )

    profile = CircuitProfile(
        circuit_name=circuit_name,
        total_laps=total_laps,
        pit_loss_seconds=pit_loss,
        compounds=compounds,
        weather_matrix=weather_matrix,
        base_lap_time_seconds=base_lap_time,
        fuel_effect_seconds_per_kg=FUEL_EFFECT,
        total_fuel_kg=INITIAL_FUEL,
        track_evolution_per_lap=pooled.track_evolution_per_lap,
        safety_car_probability=0.05,
        wet_compounds=wet_compounds,
    )

    validation_errors = profile.validate()
    if validation_errors:
        import warnings as wrn
        for err in validation_errors:
            wrn.warn(f"Validation: {err}")

    return profile
