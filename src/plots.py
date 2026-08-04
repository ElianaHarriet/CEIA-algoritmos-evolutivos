from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.circuit_profile import CircuitProfile
from src.race_model import PitStrategy, simulate_race


COMPOUND_COLORS = {
    "SOFT": "#d62728",
    "MEDIUM": "#f2a900",
    "HARD": "#37474f",
    "INTERMEDIATE": "#2e7d32",
    "WET": "#1976d2",
}
BAR_EDGE_COLOR = "#111111"


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(history, path, title="Convergencia"):
    fig, ax = plt.subplots()
    xs = [h["x"] for h in history]
    ax.plot(xs, [h["best"] for h in history], label="best")
    ax.plot(xs, [h["mean"] for h in history], label="mean", linestyle="--")
    ax.set_xlabel("generación / iteración")
    ax.set_ylabel("tiempo total de carrera (s)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    _save(fig, path)


def _results_metric(results) -> str:
    """Prefer the low-noise re-evaluation metric when present in every result."""
    return "reeval_fitness" if results and all("reeval_fitness" in r for r in results) else "best_fitness"


def plot_boxplots(results, path):
    fig, ax = plt.subplots()
    metric = _results_metric(results)
    circuits = sorted({r["circuit"] for r in results})
    positions, labels, data = [], [], []
    for ci, circuit in enumerate(circuits):
        for ai, algo in enumerate(["ga", "cem"]):
            vals = [r[metric] for r in results
                    if r["circuit"] == circuit and r["algo"] == algo]
            data.append(vals)
            positions.append(ci * 3 + ai)
            labels.append(f"{circuit[:4]}\n{algo.upper()}")
    ax.boxplot(data, positions=positions, widths=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mejor fitness (s)")
    ax.set_title("GA vs CEM — 30 corridas por circuito")
    ax.grid(True, axis="y")
    _save(fig, path)


def plot_optimal_strategy(profile: CircuitProfile, strategy: PitStrategy, path, algo=None):
    total = profile.total_laps
    fig, ax = plt.subplots(figsize=(10, 2.5))
    stint = 0
    for lap in range(1, total + 1):
        if stint < len(strategy.pit_laps) and lap == strategy.pit_laps[stint]:
            ax.axvline(lap - 0.5, color="black", linewidth=0.8)
            stint += 1
        compound = strategy.compounds[stint] if stint < strategy.n_stints else strategy.compounds[-1]
        ax.barh(0.5, 1, left=lap - 1, height=1, color=COMPOUND_COLORS.get(compound, "#9e9e9e"),
                edgecolor=BAR_EDGE_COLOR, linewidth=0.5)
    ax.set_xlim(0, total)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("vuelta")
    title = f"Estrategia óptima — {profile.circuit_name}"
    if algo:
        title += f" ({algo.upper()})"
    ax.set_title(title)
    _save(fig, path)


def plot_lap_times(profile: CircuitProfile, strategy: PitStrategy, path, algo=None):
    result = simulate_race(profile, strategy, ["dry"] * profile.total_laps)
    laps = [r.lap_number for r in result.laps]
    times = [r.lap_time for r in result.laps]
    fig, ax = plt.subplots()
    ax.plot(laps, times)
    for pit in strategy.pit_laps:
        ax.axvline(pit, color="red", linestyle="--", alpha=0.6)
    ax.set_xlabel("vuelta")
    ax.set_ylabel("tiempo de vuelta (s)")
    title = f"Evolución de tiempos — {profile.circuit_name}"
    if algo:
        title += f" ({algo.upper()})"
    ax.set_title(title)
    ax.grid(True)
    _save(fig, path)


def plot_results(payload, profiles, out_dir):
    results = payload["results"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_boxplots(results, out / "boxplots_ga_vs_cem.png")
    seen = set()
    for r in results:
        key = (r["circuit"], r["algo"])
        if key in seen:
            continue
        seen.add(key)
        plot_convergence(r["history"],
                         out / f"convergence_{r['circuit'].lower()}_{r['algo']}.png",
                         title=f"Convergencia {r['algo'].upper()} — {r['circuit']}")
    best_metric = _results_metric(results)
    for circuit, profile in profiles.items():
        for algo in ["ga", "cem"]:
            best = min((r for r in results if r["circuit"] == circuit and r["algo"] == algo),
                       key=lambda r: r[best_metric], default=None)
            if best is None:
                continue
            strategy = PitStrategy(compounds=best["compounds"], pit_laps=best["pit_laps"],
                                   initial_fuel_kg=profile.total_fuel_kg)
            plot_optimal_strategy(profile, strategy, out / f"optimal_strategy_{circuit.lower()}_{algo}.png", algo=algo)
            plot_lap_times(profile, strategy, out / f"lap_times_{circuit.lower()}_{algo}.png", algo=algo)
