import json
import sys
from pathlib import Path

from analysis import NAMES
from experiment import METHODS, UNITS, _parameters
from instances import INSTANCES_DIR, load_bks, load_instance

INSTANCE = "I2-35x7-06"
SEED = 100
POPULATION_BASED = ("ga", "memetic", "ga_final_ls")
WITH_TEMPERATURE = ("sa_standard", "sa_tuned")


def thousands(value):
    return f"{value:,}"


def plots(folder, tuning, unit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budget = UNITS[unit][1]
    configs = json.loads(Path(tuning).read_text(encoding="utf-8"))["chosen"]
    inst = load_instance(next(INSTANCES_DIR.rglob(f"{INSTANCE}.json")))
    optimum = load_bks()[INSTANCE]["bks"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for method, config in configs.items():
        trajectory = []
        r = METHODS[method][1](inst, budget=budget, seed=SEED,
                               trajectory=trajectory, unit=unit, **_parameters(config))
        population_based = method in POPULATION_BASED
        it = [t[0] for t in trajectory]
        current = [t[1] for t in trajectory]
        if not population_based:
            it, current = [0] + it, [r.initial_cost] + current
        fig, ax = plt.subplots(figsize=(8, 3.6))
        if population_based:
            ax.plot(it, current, lw=1.2, color="tab:blue",
                    label="objective of the best individual in the generation")
        else:
            best = []
            for c in current:
                best.append(min(c, best[-1]) if best else c)
            ax.plot(it, current, lw=0.4, color="tab:blue", label="objective of the current solution")
            ax.plot(it, best, lw=1.2, color="black", label="best so far")
        ax.axhline(optimum, color="tab:red", ls="--", lw=1, label=f"optimum {optimum}")
        ax.set_xlabel("generation" if population_based else "iteration")
        ax.set_ylabel("objective (total service time)")
        ax.set_ylim(optimum - 10, min(max(current), 3 * optimum) + 10)
        ax.grid(alpha=0.3)
        rows = ax.get_lines()
        if method in WITH_TEMPERATURE:
            ax2 = ax.twinx()
            ax2.plot([t[0] for t in trajectory], [t[2] for t in trajectory], lw=0.8,
                     color="tab:orange", label="temperature")
            ax2.set_yscale("log")
            ax2.set_ylabel("temperature (log scale)")
            rows = rows + ax2.get_lines()
        ax.legend(rows, [l.get_label() for l in rows], loc="upper right", fontsize=7,
                  framealpha=0.95)
        step = "generations" if population_based else "iterations"
        ax.set_title(f"{NAMES[method]}: {INSTANCE}, seed {SEED}, "
                     f"{thousands(r.extra['iterations'])} {step}, "
                     f"{thousands(budget)} {unit} evaluations, final {r.cost:g}",
                     fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / f"trajectory_{method}.png", dpi=150)
        plt.close(fig)
        print(f"{method}: initial {r.initial_cost:g}, final {r.cost:g}, "
              f"{r.extra['iterations']} {step}, {r.function_evals} function evaluations, "
              f"{r.extra['berth_evals']} berth evaluations", flush=True)


if __name__ == "__main__":
    unit = sys.argv[1] if len(sys.argv) > 1 else "function"
    folder = UNITS[unit][0]
    plots(folder / "figures", folder / "tuning.json", unit)
