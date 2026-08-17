"""Re-extract the 7 circuit profiles with the hardened weather model.

Circuits/years follow Bloque 9: Spain & Monza (2022-24), the rest (2023-24).
Requires the local FastF1 cache.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.extract_data import extract_circuit_profile

CIRCUITS = {
    "Spain": [2022, 2023, 2024],
    "Monza": [2022, 2023, 2024],
    "Japan": [2023, 2024],
    "Belgium": [2023, 2024],
    "Brazil": [2023, 2024],
    "Britain": [2023, 2024],
    "Netherlands": [2023, 2024],
}


def main() -> None:
    for name, years in CIRCUITS.items():
        profile = extract_circuit_profile(name, years)
        errors = profile.validate()
        if errors:
            print(f"[{name}] VALIDATION ERRORS: {errors}")
            sys.exit(1)
        path = f"data/profiles/{name.lower()}_profile.json"
        profile.save(path)
        r2 = profile.compounds["SOFT"].r_squared
        wp = profile.weather_pace_factors
        wet = {k: v.n_samples for k, v in profile.wet_compounds.items() if v.n_samples > 0}
        print(f"[{name}] {profile.total_laps} laps, r2={r2:.3f}, "
              f"pace={ {k: round(v, 3) for k, v in wp.items()} }, wet_samples={wet}")


if __name__ == "__main__":
    main()