import math
import random
import statistics
import time
from dataclasses import dataclass

from evaluator import Evaluator, BudgetExhausted, fcfs


@dataclass
class Result:
    cost: float
    queues: list
    function_evals: int
    initial_cost: float
    cpu_seconds: float
    extra: dict


def copy_solution(queues):
    return [list(queue) for queue in queues]


def neighbor_relocate(queues, rng, inst):
    new = copy_solution(queues)
    occupied_berths = [b for b, queue in enumerate(new) if queue]
    origin = rng.choice(occupied_berths)
    vessel = new[origin].pop(rng.randrange(len(new[origin])))
    destination = rng.choice(inst.eligible[vessel])
    new[destination].insert(rng.randint(0, len(new[destination])), vessel)
    return new, {origin, destination}


def neighbor_swap(queues, rng, inst):
    positions = [(b, i) for b, queue in enumerate(queues) for i in range(len(queue))]
    for _ in range(30):
        (b1, i1), (b2, i2) = rng.sample(positions, 2)
        if b1 == b2 or (inst.p_ij[queues[b1][i1]][b2] is not None
                        and inst.p_ij[queues[b2][i2]][b1] is not None):
            new = copy_solution(queues)
            new[b1][i1], new[b2][i2] = new[b2][i2], new[b1][i1]
            return new, {b1, b2}
    return copy_solution(queues), set()


def initial_temperature(ev, queues, costs, rng, target_prob, samples=50):
    worsenings = []
    for _ in range(samples):
        neighbor, affected = neighbor_relocate(queues, rng, ev.inst)
        new_values = ev.berths(neighbor, affected)
        ev.consume()
        delta = sum(new_values[b] - costs[b] for b in affected)
        if math.isfinite(delta) and delta > 0:
            worsenings.append(delta)
    return -statistics.median(worsenings) / math.log(target_prob)


def schedule_temperature(schedule, t0, tn, i, n):
    if schedule == "geometric":
        return t0 * (tn / t0) ** (i / n)
    if schedule.startswith("power"):
        return tn + (t0 - tn) * (1 - i / n) ** int(schedule[len("power"):])
    if schedule == "luke2":
        a = (t0 - tn) * (n + 1) / n
        return a / (i + 1) + t0 - a
    if schedule == "luke7":
        return (t0 - tn) / math.cosh(10 * i / n) + tn
    if schedule == "luke9":
        return t0 * math.exp(-math.log(t0 / tn) / n ** 2 * i ** 2)
    raise ValueError(f"unknown schedule: {schedule}")


def stepped_temperature(schedule, t0, tn, progress, cooling_steps):
    i = min(cooling_steps - 1, int(progress * cooling_steps))
    return schedule_temperature(schedule, t0, tn, i, cooling_steps - 1)


def annealing(inst, budget, seed, n_cycles, initial_accept_prob,
              final_temp_ratio, relocate_prob, schedule, cooling_steps,
              trajectory=None, unit="function"):
    rng = random.Random(seed)
    cpu_start = time.process_time()
    ev = Evaluator(inst, budget, unit)

    current = fcfs(inst)
    cost_map = ev.berths(current)
    ev.consume()
    costs = [cost_map[j] for j in range(inst.n_berths)]
    current_cost = sum(costs)
    initial_cost = current_cost
    best, best_costs, best_cost = copy_solution(current), list(costs), current_cost

    initial_temp = initial_temperature(
        ev, current, costs, rng, target_prob=initial_accept_prob)
    final_temp = initial_temp * final_temp_ratio

    iterations = 0
    convergence = [(0, ev.spent, best_cost)]
    per_cycle = (ev.budget - ev.spent) // n_cycles

    try:
        for _cycle in range(n_cycles):
            if not ev.has_budget():
                break
            current, costs, current_cost = copy_solution(best), list(best_costs), best_cost
            cycle_start = ev.spent
            cycle_end = min(ev.budget, cycle_start + per_cycle)
            cycle_size = cycle_end - cycle_start

            while ev.spent < cycle_end:
                progress = (ev.spent - cycle_start) / cycle_size
                temperature = stepped_temperature(
                    schedule, initial_temp, final_temp, progress, cooling_steps)

                if rng.random() < relocate_prob:
                    neighbor, affected = neighbor_relocate(current, rng, inst)
                else:
                    neighbor, affected = neighbor_swap(current, rng, inst)
                if not affected:
                    neighbor, affected = neighbor_relocate(current, rng, inst)

                new_values = ev.berths(neighbor, affected)
                ev.consume()
                iterations += 1
                if all(math.isfinite(value) for value in new_values.values()):
                    delta = sum(new_values[b] - costs[b] for b in affected)
                    if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                        current = neighbor
                        current_cost += delta
                        for b, value in new_values.items():
                            costs[b] = value
                        if current_cost < best_cost:
                            best, best_costs, best_cost = (
                                copy_solution(current), list(costs), current_cost)
                            convergence.append((iterations, ev.spent, best_cost))
                if trajectory is not None:
                    trajectory.append((iterations, current_cost, temperature))
    except BudgetExhausted:
        pass

    convergence.append((iterations, ev.spent, best_cost))
    return Result(
        cost=best_cost,
        queues=best,
        function_evals=ev.function_evals,
        cpu_seconds=time.process_time() - cpu_start,
        initial_cost=initial_cost,
        extra={"iterations": iterations, "iteration_unit": "move",
               "convergence": convergence, "berth_evals": ev.berth_evals},
    )
