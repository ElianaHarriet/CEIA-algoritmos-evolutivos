from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass
class CompoundParams:
    delta: float
    degradation: float
    max_laps: float
    r_squared: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CompoundParams":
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

    def to_dict(self) -> dict:
        return {
            "circuit_name": self.circuit_name,
            "total_laps": self.total_laps,
            "pit_loss_seconds": self.pit_loss_seconds,
            "compounds": {k: v.to_dict() for k, v in self.compounds.items()},
            "weather_matrix": self.weather_matrix.to_dict(),
            "base_lap_time_seconds": self.base_lap_time_seconds,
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
