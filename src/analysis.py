import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "function_evals"

METHOD_KEYS = ["sa_standard", "sa_tuned", "ig", "alns", "ga", "memetic", "ga_final_ls", "local_search"]
GROUPS = ["I2 25x5", "I2 25x7", "I2 25x10", "I2 35x7", "I2 35x10", "I3"]
NAMES = {"fcfs": "FCFS", "sa_standard": "Standard SA", "sa_tuned": "Tuned SA",
         "ig": "Iterated greedy", "alns": "ALNS", "ga": "GA",
         "memetic": "Memetic GA", "ga_final_ls": "GA + final local search",
         "local_search": "Local search"}
TEXT = {
    "run_gap": "gap per run (%)",
    "boxplot_title": "I2: gap to the optimum, {budget} {unit} evaluations, "
                     "{n} instances × {runs} runs",
    "effort_axis": "berth evaluations (log scale)",
    "mean_gap_axis": "mean gap of 10 runs (%)",
}


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return result


def wilcoxon(x, y):
    diff = [a - b for a, b in zip(x, y) if a != b]
    n = len(diff)
    if n == 0:
        return 0.0, 0.0, 0, 0.0, 1.0
    r = ranks([abs(d) for d in diff])
    w_plus = sum(rk for rk, d in zip(r, diff) if d > 0)
    w_minus = sum(rk for rk, d in zip(r, diff) if d < 0)
    mean = n * (n + 1) / 4
    ties = defaultdict(int)
    for d in diff:
        ties[abs(d)] += 1
    var = n * (n + 1) * (2 * n + 1) / 24 \
        - sum(t ** 3 - t for t in ties.values()) / 48
    z = (w_plus - mean) / math.sqrt(var) if var > 0 else 0.0
    return w_plus, w_minus, n, z, math.erfc(abs(z) / math.sqrt(2))


def _lower_gamma_series(a, x):
    summed = term = 1.0 / a
    ap = a
    for _ in range(1000):
        ap += 1
        term *= x / ap
        summed += term
        if abs(term) < abs(summed) * 1e-15:
            break
    return summed * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _upper_gamma_fraction(a, x):
    b = x + 1 - a
    c = 1 / 1e-300
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_survival(x, gl):
    if x <= 0:
        return 1.0
    a, half = gl / 2, x / 2
    if half < a + 1:
        return 1 - _lower_gamma_series(a, half)
    return _upper_gamma_fraction(a, half)


def friedman(matrix):
    n, k = len(matrix), len(matrix[0])
    summed = [0.0] * k
    correction = 0.0
    for row in matrix:
        r = ranks(row)
        for j in range(k):
            summed[j] += r[j]
        counts = defaultdict(int)
        for v in row:
            counts[v] += 1
        correction += sum(t ** 3 - t for t in counts.values())
    rank_means = [s / n for s in summed]
    chi2 = 12 / (n * k * (k + 1)) * sum(s ** 2 for s in summed) - 3 * n * (k + 1)
    denominator = 1 - correction / (n * (k ** 3 - k))
    chi2 = chi2 / denominator if denominator > 0 else 0.0
    return rank_means, chi2, k - 1, chi2_survival(chi2, k - 1)


def holm(pvalues):
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    maximum = 0.0
    for position, i in enumerate(order):
        maximum = max(maximum, min(1.0, (m - position) * pvalues[i]))
        adjusted[i] = maximum
    return adjusted


def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_rows(rows):
    grouped = defaultdict(list)
    info = {}
    for l in rows:
        grouped[(l["method"], l["instance"])].append(l)
        info[l["instance"]] = {"group": l["group"], "instance_set": l["instance_set"],
                               "bks": float(l["bks"])}
    return grouped, info


def mean_cost(grouped, method, inst):
    return statistics.fmean(float(l["cost"]) for l in grouped[(method, inst)])


def summarize_method(grouped, info, method, instances):
    mean_gaps, best_gaps, deviations = [], [], []
    at_optimum = runs = runs_optimal = 0
    all_rows = []
    for inst in instances:
        rows = grouped[(method, inst)]
        all_rows += rows
        costs = [float(l["cost"]) for l in rows]
        bks = info[inst]["bks"]
        mean_gaps.append(100 * (statistics.fmean(costs) - bks) / bks)
        best_gaps.append(100 * (min(costs) - bks) / bks)
        deviations.append(statistics.pstdev(costs) if len(costs) > 1 else 0.0)
        at_optimum += min(costs) == bks
        runs += len(costs)
        runs_optimal += sum(c == bks for c in costs)
    return {
        "mean_gap": statistics.fmean(mean_gaps),
        "best_gap": statistics.fmean(best_gaps),
        "max_mean_gap": max(mean_gaps),
        "mean_std": statistics.fmean(deviations),
        "instances_at_optimum": at_optimum,
        "instances": len(instances),
        "pct_runs_at_optimum": 100 * runs_optimal / runs,
        "runs": runs,
        "mean_function_evals": statistics.fmean(float(l["function_evals"]) for l in all_rows),
        "mean_berth_evals": statistics.fmean(float(l["berth_evals"])
                                             for l in all_rows),
        "mean_cpu_s": statistics.fmean(float(l["cpu_s"]) for l in all_rows),
    }


def analyze_test(rows):
    grouped, info = group_rows(rows)
    methods = [m for m in METHOD_KEYS if any(k[0] == m for k in grouped)]
    instances = sorted(i for i in info
                       if all(grouped[(m, i)] for m in methods + ["fcfs"]))
    output = {"methods": methods, "instances": len(instances),
              "incomplete_instances": sorted(set(info) - set(instances)),
              "overall": {}, "by_set": {}, "by_group": {}}
    all_items = ["fcfs"] + methods
    for m in all_items:
        output["overall"][m] = summarize_method(grouped, info, m, instances)
    for instance_set in ("I2", "I3"):
        sel = [i for i in instances if info[i]["instance_set"] == instance_set]
        if sel:
            output["by_set"][instance_set] = {m: summarize_method(grouped, info, m, sel)
                                              for m in all_items}
    for group in GROUPS:
        sel = [i for i in instances if info[i]["group"] == group]
        if sel:
            output["by_group"][group] = {m: summarize_method(grouped, info, m, sel)["mean_gap"]
                                         for m in all_items}

    means = {m: [mean_cost(grouped, m, i) for i in instances] for m in all_items}
    output["friedman"] = {}
    for label, sel in (
            ("overall", instances),
            ("I2", [i for i in instances if info[i]["instance_set"] == "I2"]),
            ("I3", [i for i in instances if info[i]["instance_set"] == "I3"])):
        if len(sel) < 2 or len(methods) < 2:
            continue
        idx = [instances.index(i) for i in sel]
        matrix = [[means[m][k] for m in methods] for k in idx]
        rank_means, chi2, gl, p = friedman(matrix)
        output["friedman"][label] = {"mean_ranks": dict(zip(methods, rank_means)),
                                     "chi2": chi2, "gl": gl, "p": p, "n": len(sel)}

    pairs = list(combinations(methods, 2)) + [(m, "fcfs") for m in methods]
    raw_tests = []
    for a, b in pairs:
        x, y = means[a], means[b]
        w_plus, w_minus, n, z, p = wilcoxon(x, y)
        wins = sum(u < v for u, v in zip(x, y))
        losses = sum(u > v for u, v in zip(x, y))
        raw_tests.append({
            "a": a, "b": b, "w_plus": w_plus, "w_minus": w_minus, "n": n,
            "z": z, "p": p, "wins_a": wins,
            "ties": len(x) - wins - losses, "losses_a": losses,
            "mean_diff": statistics.fmean(u - v for u, v in zip(x, y)),
        })
    for r, p_holm in zip(raw_tests, holm([r["p"] for r in raw_tests])):
        r["p_holm"] = p_holm
    output["wilcoxon"] = raw_tests
    return output, grouped, info


def budget_label(value):
    return f"{value // 1000} thousand" if value < 1_000_000 else f"{value / 1e6:g} million"


def plot_boxplot_i2(grouped, info, methods, instances, budget, unit, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [i for i in instances if info[i]["instance_set"] == "I2"]
    if not sel:
        return
    data = [[100 * (float(l["cost"]) - info[i]["bks"]) / info[i]["bks"]
             for i in sel for l in grouped[(m, i)]] for m in methods]
    runs = min(len(grouped[(m, i)]) for m in methods for i in sel)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels([NAMES[m] for m in methods], fontsize=7, rotation=20, ha="right")
    ax.set_ylabel(TEXT["run_gap"])
    ax.set_title(TEXT["boxplot_title"].format(budget=budget_label(budget), unit=unit,
                                              n=len(sel), runs=runs), fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "boxplot_i2.png", dpi=160)
    plt.close(fig)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def analyze_budget(folder, test, main):
    path = folder / "budget.csv"
    if not path.exists():
        return None
    sweep = read_rows(path)
    instances = {l["instance"] for l in sweep}
    seeds = sorted({int(l["seed"]) for l in sweep})
    offset = min(int(l["seed"]) for l in test if l["method"] != "fcfs")
    base = [l for l in test if l["method"] in METHOD_KEYS and l["instance"] in instances
            and int(l["seed"]) - offset < len(seeds)]
    all_items = sweep + base
    budgets = sorted({int(l["budget"]) for l in all_items})
    gap, ranks_by = defaultdict(dict), {}
    for budget_ in budgets:
        grouped, info = group_rows([l for l in all_items if int(l["budget"]) == budget_])
        methods = [m for m in METHOD_KEYS if any(grouped[(m, i)] for i in info)]
        sel = sorted(info)
        for m in methods:
            gap[m][budget_] = summarize_method(grouped, info, m, sel)["mean_gap"]
        matrix = [[mean_cost(grouped, m, i) for m in methods] for i in sel]
        rank_means, _, _, p = friedman(matrix)
        ranks_by[budget_] = {"mean_ranks": dict(zip(methods, rank_means)), "p": p}
    return {"budgets": budgets, "main": main, "mean_gap": gap,
            "friedman": ranks_by, "instances": sorted(instances)}


def _cost_at(convergence, spent):
    cost = convergence[0][2]
    for _, g, c in convergence:
        if g > spent:
            break
        cost = c
    return cost


def analyze_convergence(folder, main):
    runs = _read_json(folder / "convergence.json")
    if not runs:
        return None
    milestones = [main // 5, main, main * 5, main * 10]
    summary = defaultdict(dict)
    for inst in sorted({e["instance"] for e in runs}):
        for m in METHOD_KEYS:
            sel = [e for e in runs if e["instance"] == inst and e["method"] == m]
            if not sel:
                continue
            bks = sel[0]["bks"]
            summary[inst][m] = {
                "mean_gap_at": {str(k): statistics.fmean(
                    100 * (_cost_at(e["convergence"], k) - bks) / bks for e in sel)
                                for k in milestones},
                "runs_at_optimum": sum(e["cost"] == bks for e in sel),
                "runs": len(sel),
                "last_improvement_median": statistics.median(
                    e["convergence"][-2][1] if len(e["convergence"]) > 1
                    else e["convergence"][-1][1] for e in sel),
            }
    return {"milestones": milestones, "by_instance": summary}


def plot_mean_convergence(folder):
    runs = _read_json(folder / "convergence.json")
    if not runs:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    instances = sorted({e["instance"] for e in runs})
    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 3.8))
    axes = [axes] if len(instances) == 1 else list(axes)
    maximum = max(e["convergence"][-1][1] for e in runs)
    points = sorted({int(10 ** (k / 20)) for k in range(40, int(20 * math.log10(maximum)) + 1)})
    for ax, inst in zip(axes, instances):
        for m in METHOD_KEYS:
            sel = [e for e in runs if e["instance"] == inst and e["method"] == m]
            if not sel:
                continue
            bks = sel[0]["bks"]
            ax.plot(points, [statistics.fmean(100 * (_cost_at(e["convergence"], p) - bks) / bks
                                              for e in sel) for p in points],
                    label=NAMES[m], lw=1.2)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_ylim(bottom=0)
        ax.set_title(inst, fontsize=9)
        ax.set_xlabel(TEXT["effort_axis"], fontsize=8)
        ax.set_ylabel(TEXT["mean_gap_axis"], fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "figures" / "mean_convergence.png", dpi=160)
    plt.close(fig)


def main(folder=RESULTS, unit="function"):
    folder = Path(folder)
    test = read_rows(folder / "test.csv")
    result, grouped, info = analyze_test(test)
    budget = max(int(l["budget"]) for l in test)
    result["unit"] = unit
    result["budget"] = budget
    result["tuning"] = _read_json(folder / "tuning.json")
    result["schedules"] = _read_json(folder / "schedules.json")
    result["sweep"] = analyze_budget(folder, test, budget)
    result["convergence"] = analyze_convergence(folder, budget)
    instances = sorted(i for i in info if i not in result["incomplete_instances"])
    plot_boxplot_i2(grouped, info, result["methods"], instances, budget, unit,
                    folder / "figures")
    plot_mean_convergence(folder)
    (folder / "analysis.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    g = result["overall"]
    print(f"{result['instances']} complete instances; "
          f"incomplete: {len(result['incomplete_instances'])}")
    print(f"{'method':<26}{'mean gap':>10}{'best gap':>11}{'at optimum':>10}{'% runs':>8}"
          f"{'berth evals':>13}{'cpu s':>8}")
    for m in ["fcfs"] + result["methods"]:
        r = g[m]
        print(f"{NAMES[m]:<26}{r['mean_gap']:>9.3f}%{r['best_gap']:>10.3f}%"
              f"{r['instances_at_optimum']:>6}/{r['instances']:<3}"
              f"{r['pct_runs_at_optimum']:>7.1f}%{r['mean_berth_evals']:>13,.0f}"
              f"{r['mean_cpu_s']:>8.2f}")
    for label_, f in result["friedman"].items():
        pm = ", ".join(f"{NAMES[m]} {v:.2f}" for m, v in
                       sorted(f["mean_ranks"].items(), key=lambda x: x[1]))
        print(f"Friedman {label_} (n={f['n']}): chi2={f['chi2']:.1f}, p={f['p']:.2e} | {pm}")
    for w in result["wilcoxon"]:
        if w["b"] != "fcfs":
            print(f"  {NAMES[w['a']]:<24} x {NAMES[w['b']]:<24} W/T/L "
                  f"{w['wins_a']}/{w['ties']}/{w['losses_a']}  "
                  f"p_holm={w['p_holm']:.2e}")
    if result["sweep"]:
        v = result["sweep"]
        print("budget sweep (mean gap):")
        for m, gaps in v["mean_gap"].items():
            print(f"  {NAMES[m]:<26}" + "".join(f"{o:>10}: {g:6.3f}%" for o, g in sorted(gaps.items())))
    if result["convergence"]:
        c = result["convergence"]
        for inst, methods in c["by_instance"].items():
            print(f"convergence {inst} (mean gap at {c['milestones']}):")
            for m, r in methods.items():
                print(f"  {NAMES[m]:<26}" + "".join(f"{g:8.3f}%" for g in r["mean_gap_at"].values())
                      + f"   at optimum {r['runs_at_optimum']}/{r['runs']}")
    print("analysis written to", folder / "analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
