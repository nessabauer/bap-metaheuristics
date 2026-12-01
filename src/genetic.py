import math
import random
import statistics
import time
from dataclasses import dataclass

from evaluator import Evaluator, BudgetExhausted, fcfs
from annealing import Result, copy_solution, neighbor_relocate, neighbor_swap

INFEASIBLE_WEIGHT = 10 ** 9


def decode(inst, berth, order):
    queues = [[] for _ in range(inst.n_berths)]
    for vessel in order:
        queues[berth[vessel]].append(vessel)
    return queues


def encode(inst, queues):
    berth = [0] * inst.n_vessels
    starts = {}
    for j, queue in enumerate(queues):
        free_at = inst.berths[j].start
        for vessel in queue:
            berth[vessel] = j
            starts[vessel] = max(inst.arrivals[vessel], free_at)
            free_at = starts[vessel] + inst.p_ij[vessel][j]
    return berth, sorted(range(inst.n_vessels), key=lambda i: (starts[i], i))


@dataclass
class Individual:
    berth: list
    order: list
    queues: list
    costs: list
    excesses: list
    cost: float
    feasible: bool


def evaluate_individual(ev, berth, order, weight):
    ev.consume()
    queues = decode(ev.inst, berth, order)
    pairs = [ev.berth_penalized(queue, j) for j, queue in enumerate(queues)]
    costs = [c for c, _ in pairs]
    excesses = [e for _, e in pairs]
    total = sum(costs) + weight * sum(excesses)
    return Individual(berth, order, queues, costs, excesses, total,
                      math.isfinite(total) and not any(excesses))


def random_individual(inst, rng, noise):
    berth = [rng.choice(inst.eligible[i]) for i in range(inst.n_vessels)]
    order = sorted(range(inst.n_vessels),
                   key=lambda i: inst.arrivals[i] + rng.uniform(0, noise))
    return berth, order


def crossover_ox(rng, parent1, parent2):
    size = len(parent1)
    i, j = sorted(rng.sample(range(size), 2))
    child = [None] * size
    child[i:j + 1] = parent1[i:j + 1]
    inherited = set(parent1[i:j + 1])
    position = (j + 1) % size
    for k in range(size):
        gene = parent2[(j + 1 + k) % size]
        if gene not in inherited:
            child[position] = gene
            position = (position + 1) % size
    return child


def crossover(rng, parent1, parent2):
    berth = [a if rng.random() < 0.5 else b for a, b in zip(parent1.berth, parent2.berth)]
    return berth, crossover_ox(rng, parent1.order, parent2.order)


def mutate(rng, inst, berth, order, rate):
    berth, order = list(berth), list(order)
    if rng.random() < rate:
        vessel = rng.randrange(inst.n_vessels)
        berth[vessel] = rng.choice(inst.eligible[vessel])
    if rng.random() < rate:
        i, j = rng.sample(range(len(order)), 2)
        order[i], order[j] = order[j], order[i]
    return berth, order


def tournament(rng, population, k):
    return min(rng.sample(population, k), key=lambda ind: ind.cost)


def local_search(ev, individual, rng, max_steps, relocate_prob, weight, trajectory=None,
                 convergence=None):
    inst = ev.inst
    queues, costs, excesses = individual.queues, individual.costs, individual.excesses
    cost = individual.cost
    try:
        for step in range(max_steps):
            if not ev.has_budget():
                break
            if rng.random() < relocate_prob:
                neighbor, affected = neighbor_relocate(queues, rng, inst)
            else:
                neighbor, affected = neighbor_swap(queues, rng, inst)
            if not affected:
                continue
            ev.consume()
            new_values = {b: ev.berth_penalized(neighbor[b], b) for b in affected}
            delta = sum(new_values[b][0] + weight * new_values[b][1] - costs[b] - weight * excesses[b]
                        for b in affected)
            if delta < 0:
                queues = neighbor
                cost += delta
                costs, excesses = list(costs), list(excesses)
                for b, (c, e) in new_values.items():
                    costs[b], excesses[b] = c, e
                if convergence is not None and not any(excesses):
                    convergence.append((step + 1, ev.spent, cost))
            if trajectory is not None:
                trajectory.append((step + 1, cost))
    except BudgetExhausted:
        pass
    if cost < individual.cost:
        berth, order = encode(inst, queues)
        return Individual(berth, order, queues, costs, excesses, cost, not any(excesses))
    return individual


def genetic(inst, budget, seed, population_size, crossover_rate, mutation_rate,
            tournament_k, n_elite, penalty_weight, ls_steps=0,
            final_ls_share=0.0, ls_relocate_prob=0.5, trajectory=None,
            unit="function"):
    rng = random.Random(seed)
    cpu_start = time.process_time()
    ev = Evaluator(inst, budget, unit)
    limit = budget - int(final_ls_share * budget)

    berth, order = encode(inst, fcfs(inst))
    population = [evaluate_individual(ev, berth, order, penalty_weight)]
    initial_cost = population[0].cost
    best = population[0]
    noise = statistics.fmean(inst.p_ij[i][j] for i in range(inst.n_vessels)
                             for j in inst.eligible[i])
    generations = 0
    convergence = []
    try:
        while len(population) < population_size:
            berth, order = random_individual(inst, rng, noise)
            population.append(evaluate_individual(ev, berth, order, penalty_weight))
        best = min((ind for ind in population if ind.feasible), key=lambda ind: ind.cost)
        convergence.append((0, ev.spent, best.cost))
        if trajectory is not None:
            trajectory.append((0, min(ind.cost for ind in population)))

        while ev.spent < limit:
            next_generation = sorted(population, key=lambda ind: ind.cost)[:n_elite]
            while len(next_generation) < population_size and ev.spent < limit:
                parent1 = tournament(rng, population, tournament_k)
                if rng.random() < crossover_rate:
                    berth, order = crossover(rng, parent1, tournament(rng, population, tournament_k))
                else:
                    berth, order = parent1.berth, parent1.order
                berth, order = mutate(rng, inst, berth, order, mutation_rate)
                child = evaluate_individual(ev, berth, order, penalty_weight)
                if ls_steps:
                    child = local_search(ev, child, rng, ls_steps,
                                         ls_relocate_prob, penalty_weight)
                next_generation.append(child)
                if child.feasible and child.cost < best.cost:
                    best = child
            population = next_generation
            generations += 1
            convergence.append((generations, ev.spent, best.cost))
            if trajectory is not None:
                trajectory.append((generations, min(ind.cost for ind in population)))
    except BudgetExhausted:
        pass

    if final_ls_share:
        refined = local_search(ev, best, rng, budget - ev.spent, ls_relocate_prob,
                               penalty_weight)
        if refined.feasible and refined.cost < best.cost:
            best = refined
    convergence.append((generations, ev.spent, best.cost))

    return Result(
        cost=best.cost,
        queues=copy_solution(best.queues),
        function_evals=ev.function_evals,
        cpu_seconds=time.process_time() - cpu_start,
        initial_cost=initial_cost,
        extra={"iterations": generations, "iteration_unit": "generation",
               "convergence": convergence, "berth_evals": ev.berth_evals},
    )


def pure_local_search(inst, budget, seed, ls_relocate_prob, trajectory=None,
                      unit="function"):
    rng = random.Random(seed)
    cpu_start = time.process_time()
    ev = Evaluator(inst, budget, unit)
    berth, order = encode(inst, fcfs(inst))
    initial = evaluate_individual(ev, berth, order, INFEASIBLE_WEIGHT)
    convergence = [(0, ev.spent, initial.cost)]
    final = local_search(ev, initial, rng, budget - 1, ls_relocate_prob,
                         INFEASIBLE_WEIGHT, trajectory, convergence)
    convergence.append((ev.function_evals - 1, ev.spent, final.cost))
    return Result(
        cost=final.cost,
        queues=copy_solution(final.queues),
        function_evals=ev.function_evals,
        cpu_seconds=time.process_time() - cpu_start,
        initial_cost=initial.cost,
        extra={"iterations": ev.function_evals - 1, "iteration_unit": "move",
               "convergence": convergence, "berth_evals": ev.berth_evals},
    )
