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

    compounds = {}
    for compound in ["SOFT", "MEDIUM", "HARD"]:
        fit = fit_compound_degradation(laps, compound)
        compounds[compound] = CompoundParams(
            delta=fit.delta, degradation=fit.degradation, max_laps=fit.max_laps,
        )

    pit_loss = extract_pit_loss(laps)
    weather_matrix = build_weather_transition_matrix(weather)
    total_laps = int(laps["LapNumber"].max())

    fresh_soft = laps[(laps["Compound"] == "SOFT") & (laps["TyreLife"] <= 2)]
    if len(fresh_soft) > 0:
        base_time = float(fresh_soft["LapTime_seconds"].min())
    else:
        base_time = float(laps["LapTime_seconds"].min())

    return CircuitProfile(
        circuit_name=circuit_name,
        total_laps=total_laps,
        pit_loss_seconds=pit_loss,
        compounds={name: fit for name, fit in compounds.items()},
        weather_matrix=weather_matrix,
        base_lap_time_seconds=base_time,
    )
