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


def plot_convergence_comparison(history_ga, history_cem, path, circuit):
    """Side-by-side convergence of GA and CEM for the same circuit/seed."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, algo, hist in zip(axes, ["GA", "CEM"], [history_ga, history_cem]):
        xs = [h["x"] for h in hist]
        ax.plot(xs, [h["best"] for h in hist], label="best", color=(GA_COLOR if algo == "GA" else CEM_COLOR))
        ax.plot(xs, [h["mean"] for h in hist], label="mean", linestyle="--", color=(GA_COLOR if algo == "GA" else CEM_COLOR))
        ax.set_xlabel("generación / iteración")
        ax.set_title(f"{algo} — {circuit}")
        ax.legend()
        ax.grid(True)
    axes[0].set_ylabel("tiempo total de carrera (s)")
    _save(fig, path)


GA_COLOR = "#1f77b4"
CEM_COLOR = "#d62728"


def _results_metric(results) -> str:
    """Prefer the low-noise re-evaluation metric when present in every result."""
    return "reeval_fitness" if results and all("reeval_fitness" in r for r in results) else "best_fitness"


def plot_boxplots(results, path):
    """Paired per-seed difference GA-CEM by circuit.

    Positive delta means the CEM found a lower (better) fitness for that seed.
    This is the same pairing Wilcoxon uses, so the plot is a direct visual
    complement to the statistical tests.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    metric = _results_metric(results)
    circuits = sorted({r["circuit"] for r in results})

    def _key(r, idx):
        return r.get("seed", idx)

    per_circuit = {c: {} for c in circuits}
    for idx, r in enumerate(results):
        per_circuit[r["circuit"]][(_key(r, idx), r["algo"])] = r[metric]
    labels = []
    for ci, circuit in enumerate(circuits):
        ga = {s: v for (s, a), v in per_circuit[circuit].items() if a == "ga"}
        cem = {s: v for (s, a), v in per_circuit[circuit].items() if a == "cem"}
        common = sorted(ga.keys() & cem.keys())
        deltas = [ga[s] - cem[s] for s in common]
        pos = ci * 3 + 0.5
        ax.boxplot(deltas, positions=[pos], widths=0.8,
                   patch_artist=True, medianprops={"color": "black"},
                   boxprops=dict(facecolor="#9ecae1"))
        labels.append((circuit, pos))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks([p for _, p in labels])
    ax.set_xticklabels([name for name, _ in labels])
    ax.set_xlim(-1, 3 * len(circuits))
    ax.set_ylabel("diferencia GA − CEM por semilla (s)")
    ax.set_title("GA vs CEM — diferencia pareada por semilla (positivo = CEM mejor)")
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
