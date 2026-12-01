import argparse
import csv
import itertools
import json
import math
import random
import statistics
import sys
import time
from multiprocessing import Pool

from instances import PROJECT_ROOT, load_bks, load_instance, list_files
from evaluator import evaluate, fcfs
from annealing import annealing, schedule_temperature
from destroy_repair import alns, iterated_greedy
from genetic import pure_local_search, genetic

UNITS = {
    "function": (PROJECT_ROOT / "results" / "function_evals", 100_000),
    "berth": (PROJECT_ROOT / "results" / "berth_evals", 1_000_000),
}


def configure(unit):
    global UNIT, RESULTS_DIR, TUNING_FILE, SCHEDULES_FILE, MAIN_BUDGET
    UNIT = unit
    RESULTS_DIR, MAIN_BUDGET = UNITS[unit]
    TUNING_FILE = RESULTS_DIR / "tuning.json"
    SCHEDULES_FILE = RESULTS_DIR / "schedules.json"


configure("function")
TUNING_SEEDS = range(0, 5)
TEST_SEEDS = range(100, 130)
SWEEP_SEEDS = range(200, 205)
CONVERGENCE_SEEDS = range(300, 310)
SWEEP_INSTANCES = [
    "I2-25x5-02", "I2-25x5-03", "I2-25x7-02", "I2-25x7-03",
    "I2-25x10-02", "I2-25x10-03", "I2-35x7-02", "I2-35x7-03",
    "I2-35x10-02", "I2-35x10-03", "I3-i03", "I3-i04",
]
CONVERGENCE_INSTANCES = ["I2-35x7-06", "I3-i09"]
PROCESSES = 4
N_CONFIGS = 30
SAMPLING_SEEDS = {"sa_standard": "sa_padrao", "sa_tuned": "sa", "memetic": "memetico",
                  "ga_final_ls": "ga_final", "local_search": "bl"}
COOLING_STEPS = 100

METHODS = {
    "sa_standard": ("Standard SA", annealing),
    "sa_tuned": ("SA with restarts and schedule", annealing),
    "ig": ("Iterated greedy", iterated_greedy),
    "alns": ("ALNS", alns),
    "ga": ("GA", genetic),
    "memetic": ("Memetic GA", genetic),
    "ga_final_ls": ("GA with final local search", genetic),
    "local_search": ("Local search", pure_local_search),
}

_K = [(4, 7), (7, 10), (10, 15)]
_RELOCATE = [0.5, 0.7, 0.9]
_SA = {"initial_accept_prob": [0.1, 0.2, 0.4, 0.6],
       "final_temp_ratio": [1e-3, 1e-4, 1e-5],
       "relocate_prob": _RELOCATE}
_GA = {"population_size": [10, 30, 100], "crossover_rate": [0.7, 0.9, 1.0],
       "mutation_rate": [0.2, 0.4, 0.6, 0.8], "tournament_k": [2, 3, 5], "n_elite": [1, 2, 5],
       "penalty_weight": [1, 10, 100]}
SEARCH_SPACES = {
    "sa_standard": _SA,
    "sa_tuned": {"n_cycles": [1, 5, 20], **_SA},
    "ig": {"k": _K, "temp_ratio": [0.03, 0.05, 0.10]},
    "alns": {"k": _K, "w": [0.01, 0.05, 0.25], "segment_size": [50, 100, 200],
             "rho": [0.05, 0.1, 0.3]},
    "ga": _GA,
    "memetic": {**_GA, "ls_steps": [5, 20, 100, 500, 2000],
                "ls_relocate_prob": _RELOCATE},
    "ga_final_ls": {**_GA, "final_ls_share": [0.1, 0.3, 0.5],
                    "ls_relocate_prob": _RELOCATE},
    "local_search": {"ls_relocate_prob": _RELOCATE},
}

SCHEDULES = ["geometric", "power2", "power3", "power5", "power8", "power10",
             "luke2", "luke7", "luke9"]
SCHEDULE_BASES = {
    "sa_1": ("sa_tuned", {"n_cycles": 1, "initial_accept_prob": 0.6,
                          "final_temp_ratio": 1e-4, "relocate_prob": 0.7}),
    "sa_20": ("sa_tuned", {"n_cycles": 20, "initial_accept_prob": 0.4,
                           "final_temp_ratio": 1e-4, "relocate_prob": 0.7}),
    "alns": ("alns", {"k": (4, 7), "w": 0.05, "segment_size": 100, "rho": 0.1}),
}

COLUMNS = [
    "stage", "instance", "instance_set", "group", "vessels", "berths", "bks",
    "method", "config", "budget", "seed", "cost", "gap_pct",
    "function_evals", "berth_evals", "cpu_s",
]


def group_of(identifier):
    if identifier.startswith("I2-"):
        return "I2 " + identifier.split("-")[1]
    return "I3"


def is_tuning(identifier):
    if identifier.startswith("I2-"):
        return identifier.endswith("-01")
    return identifier in {"I3-i01", "I3-i02"}


def list_instances():
    catalog = load_bks()
    instances = []
    for path in list_files():
        inst = load_instance(path)
        ref = catalog[inst.name]
        instances.append({
            "path": str(path), "id": inst.name, "instance_set": ref["instance_set"],
            "group": group_of(inst.name), "vessels": inst.n_vessels,
            "berths": inst.n_berths, "bks": ref["bks"],
        })
    return instances


_CACHE = {}


def _instance(path):
    if path not in _CACHE:
        _CACHE[path] = load_instance(path)
    return _CACHE[path]


def _parameters(config):
    kwargs = dict(config)
    if "k" in kwargs:
        kwargs["k_min"], kwargs["k_max"] = kwargs.pop("k")
    return kwargs


def _run_method(inst, info, method, config, budget, seed):
    r = METHODS[method][1](inst, budget=budget, seed=seed, unit=UNIT,
                           **_parameters(config))
    recomputed = evaluate(inst, r.queues)
    if not math.isfinite(recomputed) or recomputed != r.cost:
        raise AssertionError(
            f"{method} on {info['id']}: returned {r.cost}, recomputed {recomputed}")
    spent = r.function_evals if UNIT == "function" else r.extra["berth_evals"]
    if spent > budget:
        raise AssertionError(f"{method} on {info['id']}: {spent} > {budget}")
    return r


def run_one(task):
    stage, info, method, config, budget, seed = task
    inst = _instance(info["path"])
    if method == "fcfs":
        cpu = time.process_time()
        r_cost, r_evals, r_berth = evaluate(inst, fcfs(inst)), 1, inst.n_berths
        r_cpu = time.process_time() - cpu
    else:
        r = _run_method(inst, info, method, config, budget, seed)
        r_cost, r_evals, r_cpu = r.cost, r.function_evals, r.cpu_seconds
        r_berth = r.extra["berth_evals"]
    if r_cost < info["bks"]:
        raise AssertionError(
            f"{method} on {info['id']}: cost {r_cost} below the optimum "
            f"{info['bks']}; wrong conversion or evaluator")
    return {
        "stage": stage, "instance": info["id"], "instance_set": info["instance_set"],
        "group": info["group"], "vessels": info["vessels"],
        "berths": info["berths"], "bks": info["bks"], "method": method,
        "config": json.dumps(config, sort_keys=True), "budget": budget,
        "seed": seed, "cost": r_cost,
        "gap_pct": round(100 * (r_cost - info["bks"]) / info["bks"], 4),
        "function_evals": r_evals, "berth_evals": r_berth, "cpu_s": round(r_cpu, 4),
    }


def _task_key(task):
    _, info, method, config, budget, seed = task
    return (info["id"], method, json.dumps(config, sort_keys=True), budget, seed)


def _row_key(l):
    return (l["instance"], l["method"], l["config"], int(l["budget"]), int(l["seed"]))


def run_tasks(tasks, output, processes=PROCESSES):
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if output.exists():
        with output.open(encoding="utf-8", newline="") as f:
            existing = [l for l in csv.DictReader(f)
                        if all(v is not None for v in l.values())][:-1]
    done = {_row_key(l) for l in existing}
    pending = [t for t in tasks if _task_key(t) not in done]
    print(f"  {len(existing)} already done, {len(pending)} to do", flush=True)
    rows = list(existing)
    start = time.perf_counter()
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(existing)
        if pending:
            with Pool(processes, initializer=configure, initargs=(UNIT,)) as pool:
                for k, row in enumerate(
                        pool.imap_unordered(run_one, pending, chunksize=4), 1):
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)
                    if k % 200 == 0 or k == len(pending):
                        print(f"  {k}/{len(pending)} runs "
                              f"({time.perf_counter() - start:.0f} s)", flush=True)
    return rows


def _fixed(method):
    if method == "sa_standard":
        return {"n_cycles": 1, "schedule": "geometric", "cooling_steps": COOLING_STEPS}
    if method in ("sa_tuned", "alns"):
        schedule = json.loads(SCHEDULES_FILE.read_text(encoding="utf-8"))["chosen"][method]
        return {"schedule": schedule, "cooling_steps": COOLING_STEPS}
    return {}


def configurations(method):
    space = SEARCH_SPACES[method]
    names = list(space)
    all_configs = [dict(zip(names, values))
                   for values in itertools.product(*(space[n] for n in names))]
    if len(all_configs) > N_CONFIGS:
        all_configs = random.Random(SAMPLING_SEEDS.get(method, method)).sample(all_configs, N_CONFIGS)
    return [{**_fixed(method), **c} for c in all_configs]


def _config_key(config):
    return json.dumps(config, sort_keys=True)


def _mean_gap(rows, method, config):
    key = _config_key(config)
    return statistics.fmean(float(l["gap_pct"]) for l in rows
                            if l["method"] == method and l["config"] == key)


def stage_schedules(instances):
    tune_set = [i for i in instances if is_tuning(i["id"])]
    tasks = [("schedules", info, method, {**base, "schedule": schedule, "cooling_steps": COOLING_STEPS},
              MAIN_BUDGET, s)
             for method, base in SCHEDULE_BASES.values()
             for schedule in SCHEDULES
             for info in tune_set
             for s in TUNING_SEEDS]
    print(f"schedules: {len(tasks)} runs")
    rows = run_tasks(tasks, RESULTS_DIR / "schedules.csv")
    order = sorted(SCHEDULES, key=lambda c: schedule_temperature(c, 1.0, 1e-4, COOLING_STEPS // 2,
                                                                 COOLING_STEPS - 1))
    gaps = {version: {c: _mean_gap(rows, method,
                                   {**base, "schedule": c, "cooling_steps": COOLING_STEPS})
                      for c in order}
            for version, (method, base) in SCHEDULE_BASES.items()}
    mean_sa = {c: (gaps["sa_1"][c] + gaps["sa_20"][c]) / 2 for c in order}
    chosen = {"sa_tuned": min(mean_sa, key=mean_sa.get),
              "alns": min(gaps["alns"], key=gaps["alns"].get)}
    SCHEDULES_FILE.write_text(json.dumps({
        "cooling_steps": COOLING_STEPS, "most_aggressive_first": order,
        "mean_gap": {v: {c: round(g, 4) for c, g in d.items()} for v, d in gaps.items()},
        "chosen": chosen}, indent=2), encoding="utf-8")
    for version, d in gaps.items():
        print(version, {c: round(g, 3) for c, g in d.items()})
    print("chosen:", chosen)


def stage_tune(instances):
    tune_set = [i for i in instances if is_tuning(i["id"])]
    configs = {m: configurations(m) for m in METHODS}
    tasks = [("tuning", info, method, config, MAIN_BUDGET, s)
             for method in METHODS
             for config in configs[method]
             for info in tune_set
             for s in TUNING_SEEDS]
    print(f"tuning: {len(tune_set)} instances, {len(tasks)} runs")
    rows = run_tasks(tasks, RESULTS_DIR / "tuning.csv")
    chosen, summary = {}, {}
    for method in METHODS:
        means = {_config_key(c): _mean_gap(rows, method, c) for c in configs[method]}
        best = min(means, key=means.get)
        chosen[method] = json.loads(best)
        summary[method] = {c: round(g, 4) for c, g in sorted(means.items(),
                                                             key=lambda x: x[1])}
        print(f"  {METHODS[method][0]:<28} mean gap {means[best]:.3f}%  {best}")
    TUNING_FILE.write_text(json.dumps({
        "budget": MAIN_BUDGET,
        "instances": [i["id"] for i in tune_set],
        "seeds": list(TUNING_SEEDS),
        "configs_per_method": N_CONFIGS,
        "chosen": chosen,
        "mean_gap_per_config": summary,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def _tuned():
    return json.loads(TUNING_FILE.read_text(encoding="utf-8"))["chosen"]


def stage_test(instances):
    test = [i for i in instances if not is_tuning(i["id"])]
    tuned = _tuned()
    tasks = [("test", info, "fcfs", {}, 0, 0) for info in test]
    slow = ("ig", "alns")
    order = [m for m in METHODS if m not in slow] + list(slow)
    tasks += [("test", info, method, tuned[method], MAIN_BUDGET, s)
              for method in order
              for info in test
              for s in TEST_SEEDS]
    print(f"test: {len(test)} instances, {len(tasks)} runs")
    run_tasks(tasks, RESULTS_DIR / "test.csv")


def stage_budget(instances):
    selected = [i for i in instances if i["id"] in SWEEP_INSTANCES]
    tuned = _tuned()
    budgets = [MAIN_BUDGET // 5, MAIN_BUDGET * 5]
    tasks = [("budget", info, method, tuned[method], budget, s)
             for budget in budgets
             for method in METHODS
             for info in selected
             for s in SWEEP_SEEDS]
    print(f"budget sweep {budgets}: {len(tasks)} runs")
    run_tasks(tasks, RESULTS_DIR / "budget.csv")


def run_convergence(task):
    info, method, config, budget, seed = task
    r = _run_method(_instance(info["path"]), info, method, config, budget, seed)
    return {"instance": info["id"], "bks": info["bks"], "method": method,
            "config": config, "seed": seed, "cost": r.cost,
            "initial_cost": r.initial_cost, "function_evals": r.function_evals,
            "berth_evals": r.extra["berth_evals"], "cpu_s": r.cpu_seconds,
            "iterations": r.extra["iterations"], "iteration_unit": r.extra["iteration_unit"],
            "convergence": r.extra["convergence"]}


def stage_convergence(instances):
    tuned = _tuned()
    by_id = {i["id"]: i for i in instances}
    budget = MAIN_BUDGET * 10
    tasks = [(by_id[ident], method, tuned[method], budget, s)
             for ident in CONVERGENCE_INSTANCES
             for method in METHODS
             for s in CONVERGENCE_SEEDS]
    print(f"convergence: {len(tasks)} runs of {budget}")
    start = time.perf_counter()
    runs = []
    with Pool(PROCESSES, initializer=configure, initargs=(UNIT,)) as pool:
        for k, r in enumerate(pool.imap_unordered(run_convergence, tasks), 1):
            runs.append(r)
            if k % 20 == 0:
                print(f"  {k}/{len(tasks)} ({time.perf_counter() - start:.0f} s)", flush=True)
    (RESULTS_DIR / "convergence.json").write_text(json.dumps(runs), encoding="utf-8")


STAGES = {"schedules": stage_schedules, "tune": stage_tune, "test": stage_test,
          "budget": stage_budget, "convergence": stage_convergence}


def main():
    parser = argparse.ArgumentParser(description="Cordeau I2/I3 protocol")
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--unit", choices=list(UNITS), default="function")
    args = parser.parse_args()
    configure(args.unit)
    STAGES[args.stage](list_instances())
    return 0


if __name__ == "__main__":
    sys.exit(main())
