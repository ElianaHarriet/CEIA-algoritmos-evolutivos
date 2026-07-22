import numpy as np
import pandas as pd
import fastf1

from src.circuit_profile import CircuitProfile, CompoundParams
from src.degradation import fit_compound_degradation, fit_degradation_pooled
from src.pit_loss import extract_pit_loss
from src.weather_model import build_weather_transition_matrix


FUEL_EFFECT = 0.03
INITIAL_FUEL = 110.0


def _lap_time_to_seconds(lt) -> float:
    if hasattr(lt, "total_seconds"):
        return lt.total_seconds()
    return float(lt)


def _load_session(year: int, circuit: str):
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
    years: list,
) -> CircuitProfile:
    all_laps = []
    all_weather = []

    for year in years:
        laps, weather = _load_session(year, circuit_name)
        all_laps.append(laps)
        all_weather.append(weather)

    laps = pd.concat(all_laps, ignore_index=True)
    weather = pd.concat(all_weather, ignore_index=True)

    laps_clean = laps.copy()
    for col in ["IsAccurate", "TrackStatus"]:
        if col not in laps_clean.columns:
            laps_clean[col] = True if col == "IsAccurate" else "1"
    laps_clean = laps_clean[(laps_clean["IsAccurate"] == True) & (laps_clean["TrackStatus"] == "1")]
    if len(laps_clean) < 10:
        laps_clean = laps

    pooled = fit_degradation_pooled(laps_clean, fuel_effect=FUEL_EFFECT, initial_fuel=INITIAL_FUEL)

    fresh_soft = laps_clean[(laps_clean["Compound"] == "SOFT") & (laps_clean["TyreLife"] <= 2)]
    base_lap_time = (
        float(fresh_soft["LapTime_seconds"].min())
        if len(fresh_soft) > 0
        else float(laps_clean["LapTime_seconds"].min())
    )

    med_delta = max(0.0, pooled.compounds["MEDIUM"].delta)
    hard_delta = max(med_delta, pooled.compounds["HARD"].delta)

    compounds = {}
    for name in ["SOFT", "MEDIUM", "HARD"]:
        if name == "SOFT":
            cd = 0.0
        elif name == "MEDIUM":
            cd = med_delta
        else:
            cd = hard_delta
        compounds[name] = CompoundParams(
            delta=cd,
            degradation=pooled.compounds[name].degradation,
            max_laps=pooled.compounds[name].max_laps,
            r_squared=pooled.compounds[name].r_squared,
        )

    pit_loss = extract_pit_loss(laps)
    weather_matrix = build_weather_transition_matrix(weather)
    total_laps = int(laps["LapNumber"].max())

    return CircuitProfile(
        circuit_name=circuit_name,
        total_laps=total_laps,
        pit_loss_seconds=pit_loss,
        compounds=compounds,
        weather_matrix=weather_matrix,
        base_lap_time_seconds=base_lap_time,
        fuel_effect_seconds_per_kg=FUEL_EFFECT,
        fuel_consumption_kg=INITIAL_FUEL,
        track_evolution_per_lap=pooled.track_evolution_per_lap,
    )
