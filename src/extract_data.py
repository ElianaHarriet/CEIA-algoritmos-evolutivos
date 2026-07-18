import numpy as np
import pandas as pd
import fastf1

from src.circuit_profile import CircuitProfile, CompoundParams
from src.degradation import fit_compound_degradation
from src.pit_loss import extract_pit_loss
from src.weather_model import build_weather_transition_matrix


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

    fits = {}
    for compound in ["SOFT", "MEDIUM", "HARD"]:
        fits[compound] = fit_compound_degradation(laps, compound)

    fresh_soft = laps[(laps["Compound"] == "SOFT") & (laps["TyreLife"] <= 2)]
    base_lap_time = (
        float(fresh_soft["LapTime_seconds"].min())
        if len(fresh_soft) > 0
        else float(laps["LapTime_seconds"].min())
    )

    compounds = {}
    for name, fit in fits.items():
        fresh_laps = laps[(laps["Compound"] == name) & (laps["TyreLife"].between(1, 2))]
        if len(fresh_laps) > 0:
            compound_delta = float(fresh_laps["LapTime_seconds"].quantile(0.1)) - base_lap_time
        else:
            compound_delta = fit.delta - base_lap_time
        compounds[name] = CompoundParams(
            delta=compound_delta,
            degradation=fit.degradation,
            max_laps=fit.max_laps,
            r_squared=fit.r_squared,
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
    )
