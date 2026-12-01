import math
import random
import statistics
import sys
from itertools import permutations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from types import SimpleNamespace

from instances import (BKS_PATH, INSTANCES_DIR, load_bks,
                       load_instance, list_files)
from evaluator import (
    Evaluator,
    Berth,
    Instance,
    evaluate,
    fcfs,
    simulate_sequence,
)
from annealing import annealing
from destroy_repair import alns, iterated_greedy
from genetic import (
    encode,
    crossover,
    crossover_ox,
    decode,
    genetic,
    random_individual,
    mutate,
)


def simple_instance(data, n_berths):
    arrivals = [arrival for arrival, _ in data]
    berths = [Berth(0, math.inf) for _ in range(n_berths)]
    p_ij = [[duration] * n_berths for _, duration in data]
    return Instance(arrivals, berths, p_ij, "")


def letter(idx):
    return chr(ord("A") + idx)


EXAMPLE_INSTANCE = simple_instance(
    [(0, 10), (0, 10), (1, 1), (2, 1)], n_berths=2)

MEDIUM_INSTANCE = simple_instance(
    [(0, 8), (0, 6), (1, 2), (2, 1), (3, 5), (4, 2)], n_berths=2)


def generate_random_instance(n_vessels, n_berths, seed,
                             duration_min=4, duration_max=40):
    rng = random.Random(seed)
    mean_duration = (duration_min + duration_max) / 2
    horizon = max(1, int(n_vessels * mean_duration / n_berths))
    pairs = [(rng.randint(0, horizon), rng.randint(duration_min, duration_max))
             for _ in range(n_vessels)]
    pairs.sort(key=lambda pair: pair[0])
    return simple_instance(pairs, n_berths)


def brute_force(inst):
    best_queues, best_total, n_tests = None, math.inf, 0
    for global_order in permutations(range(inst.n_vessels)):
        for assignment in product(range(inst.n_berths), repeat=inst.n_vessels):
            queues = [[] for _ in range(inst.n_berths)]
            for idx in global_order:
                queues[assignment[idx]].append(idx)
            cost = evaluate(inst, queues)
            n_tests += 1
            if cost < best_total:
                best_total, best_queues = cost, queues
    return best_queues, best_total, n_tests


def show_solution(inst, queues, title):
    cost = evaluate(inst, queues)
    print(f"\n{title}: total service time = {cost}")
    for j, queue in enumerate(queues):
        _, timetable = simulate_sequence(inst, queue, j)
        row = "  ".join(f"{letter(idx)}[{ini}->{end}]" for idx, ini, end in timetable)
        print(f"  berth {j}: {row}")
    return cost


def compare(inst, title):
    print(f"\n=== {title}: {inst.n_vessels} vessels, {inst.n_berths} berths ===")
    for i, arrival in enumerate(inst.arrivals):
        print(f"  {letter(i)}: arrives at {arrival}, takes {inst.p_ij[i][0]}")
    fcfs_cost = show_solution(inst, fcfs(inst), "FCFS (arrival order)")
    queues, optimal_cost, n_tests = brute_force(inst)
    show_solution(inst, queues, f"Optimum by brute force ({n_tests} tests)")
    print(f"  >> FCFS is {fcfs_cost - optimal_cost} above the optimum "
          f"({100 * (fcfs_cost - optimal_cost) / fcfs_cost:.1f}%).")


def selfcheck_evaluator():
    cases = [EXAMPLE_INSTANCE, MEDIUM_INSTANCE]
    cases += [generate_random_instance(n, m, seed=s)
              for n, m, s in [(12, 3, 1), (25, 5, 2), (40, 7, 3)]]
    for inst in cases:
        queues = fcfs(inst)
        full = evaluate(inst, queues)
        ev = Evaluator(inst, 1000, "berth")
        assert sum(ev.berths(queues).values()) == full
        assert ev.berth_evals == inst.n_berths and ev.function_evals == 0
    print(f"self-check: full and per-berth evaluation agree on "
          f"{len(cases)} instances.")


def selfcheck_chromosome():
    rng = random.Random(0)
    for inst in [EXAMPLE_INSTANCE, MEDIUM_INSTANCE,
                 generate_random_instance(25, 5, seed=1),
                 generate_random_instance(60, 13, seed=2)]:
        queues = fcfs(inst)
        berth, order = encode(inst, queues)
        assert decode(inst, berth, order) == queues
        vessels = list(range(inst.n_vessels))

        def make_parent():
            b, o = random_individual(inst, rng, noise=10)
            return SimpleNamespace(berth=b, order=o)

        for _ in range(200):
            p1, p2 = make_parent(), make_parent()
            assert sorted(crossover_ox(rng, p1.order, p2.order)) == vessels, "invalid OX"
            b, o = crossover(rng, p1, p2)
            assert all(b[i] in (p1.berth[i], p2.berth[i]) for i in vessels), "berth not inherited"
            assert sorted(o) == vessels
            b, o = mutate(rng, inst, b, o, 1.0)
            assert sorted(o) == vessels, "mutation broke the order"
            assert all(b[i] in inst.eligible[i] for i in vessels), "forbidden berth"
            queue = decode(inst, b, o)
            assert len(queue) == inst.n_berths and sorted(i for f in queue for i in f) == vessels
    print("self-check: chromosome, crossover and mutation preserve the structure.")


def demonstrate(methods, budget=10_000, n_runs=10):
    for inst, title in [(EXAMPLE_INSTANCE, "4 vessels"), (MEDIUM_INSTANCE, "6 vessels")]:
        fcfs_cost = evaluate(inst, fcfs(inst))
        _, optimum, _ = brute_force(inst)
        print(f"\n{title}: FCFS = {fcfs_cost}, optimum = {optimum}")
        for name, function, parameters in methods:
            costs = [function(inst, budget=budget, seed=s, **parameters).cost
                     for s in range(n_runs)]
            at_optimum = sum(c == optimum for c in costs)
            print(f"  {name:<22} best {min(costs):>4}   "
                  f"mean {statistics.fmean(costs):6.1f}   "
                  f"at optimum {at_optimum}/{n_runs}")


def validate_instances():
    if not (BKS_PATH.exists() and INSTANCES_DIR.exists()):
        print("Cordeau instances not found in data/cordeau: validation skipped")
        return
    catalog = load_bks()
    files = list_files()
    assert len(catalog) == 80 and len(files) == 80
    for path in files:
        inst = load_instance(path)
        ref = catalog[inst.name]
        assert (ref["vessels"], ref["berths"]) == (inst.n_vessels, inst.n_berths), path
        assert all(inst.eligible), f"{path}: vessel without an eligible berth"
        print(f"OK {inst.name}: {inst.n_vessels} vessels, {inst.n_berths} berths, "
              f"optimum {catalog[inst.name]['bks']}")
    print(f"{len(files)} valid instances")


if __name__ == "__main__":
    validate_instances()
    selfcheck_evaluator()
    compare(EXAMPLE_INSTANCE, "Example with 4 vessels")
    compare(MEDIUM_INSTANCE, "Example with 6 vessels")
    selfcheck_chromosome()
    SA = dict(n_cycles=1, initial_accept_prob=0.4, final_temp_ratio=1e-4,
              relocate_prob=0.7, schedule="geometric", cooling_steps=100)
    GA = dict(population_size=20, crossover_rate=0.9, mutation_rate=0.4, tournament_k=3,
              n_elite=2, penalty_weight=10)
    demonstrate([("simulated annealing", annealing, SA),
                 ("iterated greedy", iterated_greedy,
                  dict(k_min=4, k_max=7, temp_ratio=0.05)),
                 ("ALNS", alns, dict(k_min=4, k_max=7, w=0.05, segment_size=100,
                                     rho=0.1, schedule="geometric", cooling_steps=100)),
                 ("genetic", genetic, GA),
                 ("genetic memetic", genetic,
                  dict(GA, ls_steps=20, ls_relocate_prob=0.5))])
