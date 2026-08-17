from dataclasses import dataclass, asdict, field
from typing import Dict, List


@dataclass
class CompoundParams:
    base_time: float
    alpha: float
    max_laps: float
    r_squared: float = 0.0
    n_samples: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CompoundParams":
        data = dict(data)
        if "delta" in data and "base_time" not in data:
            data["base_time"] = data.pop("delta")
        if "degradation" in data and "alpha" not in data:
            data["alpha"] = data.pop("degradation")
        return cls(**data)


@dataclass
class WeatherMatrix:
    states: List[str]
    transition_probs: List[List[float]]
    dry_ratio: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "WeatherMatrix":
        return cls(**data)


@dataclass
class CircuitProfile:
    circuit_name: str
    total_laps: int
    pit_loss_seconds: float
    compounds: Dict[str, CompoundParams]
    weather_matrix: WeatherMatrix
    base_lap_time_seconds: float
    fuel_effect_seconds_per_kg: float = 0.03
    total_fuel_kg: float = 110.0
    track_evolution_per_lap: float = 0.0
    safety_car_probability: float = 0.05
    wet_compounds: Dict[str, CompoundParams] = field(default_factory=dict)
    weather_pace_factors: Dict[str, float] = field(
        default_factory=lambda: {"dry": 1.0, "intermediate": 1.03, "wet": 1.06}
    )
    r_squared_oos: float | None = None

    def to_dict(self) -> dict:
        return {
            "circuit_name": self.circuit_name,
            "total_laps": self.total_laps,
            "pit_loss_seconds": self.pit_loss_seconds,
            "compounds": {k: v.to_dict() for k, v in self.compounds.items()},
            "weather_matrix": self.weather_matrix.to_dict(),
            "base_lap_time_seconds": self.base_lap_time_seconds,
            "fuel_effect_seconds_per_kg": self.fuel_effect_seconds_per_kg,
            "total_fuel_kg": self.total_fuel_kg,
            "track_evolution_per_lap": self.track_evolution_per_lap,
            "safety_car_probability": self.safety_car_probability,
            "wet_compounds": {k: v.to_dict() for k, v in self.wet_compounds.items()},
            "weather_pace_factors": dict(self.weather_pace_factors),
            "r_squared_oos": self.r_squared_oos,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CircuitProfile":
        return cls(
            circuit_name=data["circuit_name"],
            total_laps=data["total_laps"],
            pit_loss_seconds=data["pit_loss_seconds"],
            compounds={k: CompoundParams.from_dict(v) for k, v in data["compounds"].items()},
            weather_matrix=WeatherMatrix.from_dict(data["weather_matrix"]),
            base_lap_time_seconds=data["base_lap_time_seconds"],
            fuel_effect_seconds_per_kg=data.get("fuel_effect_seconds_per_kg", 0.03),
            total_fuel_kg=data.get("total_fuel_kg", data.get("fuel_consumption_kg", 110.0)),
            track_evolution_per_lap=data.get("track_evolution_per_lap", 0.0),
            safety_car_probability=data.get("safety_car_probability", 0.05),
            wet_compounds={k: CompoundParams.from_dict(v) for k, v in data.get("wet_compounds", {}).items()},
            weather_pace_factors=data.get("weather_pace_factors", {"dry": 1.0, "intermediate": 1.03, "wet": 1.06}),
            r_squared_oos=data.get("r_squared_oos"),
        )

    def save(self, path: str) -> None:
        import json
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CircuitProfile":
        import json
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def validate(self) -> List[str]:
        errors = []
        if self.total_laps <= 0:
            errors.append(f"total_laps={self.total_laps} must be > 0")
        if self.pit_loss_seconds <= 0:
            errors.append(f"pit_loss_seconds={self.pit_loss_seconds} must be > 0")
        if self.pit_loss_seconds > 120.0:
            errors.append(f"pit_loss_seconds={self.pit_loss_seconds} > 120.0, possible red flag")
        if self.base_lap_time_seconds <= 0:
            errors.append(f"base_lap_time_seconds={self.base_lap_time_seconds} must be > 0")
        for name in ["SOFT", "MEDIUM", "HARD"]:
            cp = self.compounds.get(name)
            if cp is None:
                errors.append(f"missing compound {name}")
                continue
            if cp.base_time <= 0:
                errors.append(f"{name}.base_time={cp.base_time} must be > 0")
            if cp.alpha < 0:
                errors.append(f"{name}.alpha={cp.alpha} is negative")
            if cp.n_samples > 0 and cp.max_laps <= 0:
                errors.append(f"{name}.max_laps={cp.max_laps} but n_samples={cp.n_samples}")
        if self.track_evolution_per_lap < -1.0 or self.track_evolution_per_lap > 1.0:
            errors.append(f"track_evolution_per_lap={self.track_evolution_per_lap} is unrealistic (expected |val| < 1.0)")
        if self.fuel_effect_seconds_per_kg < 0 or self.fuel_effect_seconds_per_kg > 1.0:
            errors.append(f"fuel_effect_seconds_per_kg={self.fuel_effect_seconds_per_kg} out of range [0, 1.0]")
        if self.safety_car_probability < 0 or self.safety_car_probability > 1.0:
            errors.append(f"safety_car_probability={self.safety_car_probability} out of range [0, 1]")
        if self.total_fuel_kg <= 0:
            errors.append(f"total_fuel_kg={self.total_fuel_kg} must be > 0")
        wm = self.weather_matrix
        if len(wm.states) == 0:
            errors.append("weather_matrix has 0 states")
        valid_states = {"dry", "intermediate", "wet"}
        for s in wm.states:
            if s not in valid_states:
                errors.append(f"weather_matrix invalid state '{s}', expected one of {valid_states}")
        n_states = len(wm.states)
        if len(wm.transition_probs) != n_states:
            errors.append(f"weather_matrix transition_probs has {len(wm.transition_probs)} rows but {n_states} states")
        for i, row in enumerate(wm.transition_probs):
            if len(row) != n_states:
                errors.append(f"weather row {i} has {len(row)} entries but {n_states} states")
            if abs(sum(row) - 1.0) > 0.01:
                errors.append(f"weather row {i} sums to {sum(row):.3f}, expected 1.0")
        for name, cp in self.wet_compounds.items():
            if cp.alpha < 0:
                errors.append(f"{name}.alpha={cp.alpha} is negative")
            if cp.n_samples > 0 and cp.max_laps <= 0:
                errors.append(f"{name}.max_laps={cp.max_laps} but n_samples={cp.n_samples}")
        for state, factor in self.weather_pace_factors.items():
            if state not in {"dry", "intermediate", "wet"}:
                errors.append(f"weather_pace_factors has invalid state '{state}'")
            if not (1.0 <= factor <= 1.5):
                errors.append(f"weather_pace_factors['{state}']={factor} out of range [1.0, 1.5]")
        factors = self.weather_pace_factors
        if not (
            factors.get("dry", 1.0)
            <= factors.get("intermediate", 1.03)
            <= factors.get("wet", 1.06)
        ):
            errors.append(
                f"weather_pace_factors not monotone (dry < intermediate < wet): {factors}"
            )
        return errors
