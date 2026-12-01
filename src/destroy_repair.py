import math
import random
import statistics
import time
from dataclasses import dataclass

from evaluator import Evaluator, BudgetExhausted, fcfs, simulate_sequence
from annealing import Result, copy_solution, stepped_temperature


def _positions(queues):
    return [(b, i) for b, queue in enumerate(queues) for i in range(len(queue))]


def _remove_positions(queues, positions):
    new = copy_solution(queues)
    by_berth = {}
    for b, i in positions:
        by_berth.setdefault(b, []).append(i)
    removed = []
    for b, indices in by_berth.items():
        for i in sorted(indices, reverse=True):
            removed.append(new[b].pop(i))
    return new, removed, set(by_berth)


def remove_random(ev, queues, k, rng):
    chosen = rng.sample(_positions(queues), k)
    return _remove_positions(queues, chosen)


def _service_per_vessel(ev, queues):
    ev.count_berths(ev.inst.n_berths)
    services = {}
    for j, queue in enumerate(queues):
        _, timetable = simulate_sequence(ev.inst, queue, j)
        for idx, _, end in timetable:
            services[idx] = end - ev.inst.arrivals[idx]
    return services


def remove_worst(ev, queues, k, rng, bias=3):
    services = _service_per_vessel(ev, queues)
    by_service = sorted(services, key=lambda idx: -services[idx])
    targets = []
    attempts = 0
    while len(targets) < k and attempts < 20 * k:
        attempts += 1
        vessel = by_service[int(len(by_service) * (rng.random() ** bias))]
        if vessel not in targets:
            targets.append(vessel)
    positions = [(b, i) for b, queue in enumerate(queues)
                 for i, idx in enumerate(queue) if idx in targets]
    return _remove_positions(queues, positions)


def remove_block(ev, queues, k, rng):
    with_vessels = [b for b, queue in enumerate(queues) if queue]
    berth = rng.choice(with_vessels)
    queue = queues[berth]
    size = min(k, len(queue))
    start = rng.randint(0, len(queue) - size)
    return _remove_positions(queues,
                             [(berth, i) for i in range(start, start + size)])


def remove_related(ev, queues, k, rng):
    all_items = [(b, i, queue[i]) for b, queue in enumerate(queues)
                 for i in range(len(queue))]
    _, _, drawn = rng.choice(all_items)
    ref_arrival = ev.inst.arrivals[drawn]
    by_proximity = sorted(
        all_items, key=lambda t: abs(ev.inst.arrivals[t[2]] - ref_arrival))
    chosen = [(b, i) for b, i, _ in by_proximity[:k]]
    return _remove_positions(queues, chosen)


def _best_position(ev, partial, costs, vessel):
    best = None
    for b in ev.inst.eligible[vessel]:
        queue = partial[b]
        for pos in range(len(queue) + 1):
            cost = ev.berth(queue[:pos] + [vessel] + queue[pos:], b)
            if not math.isfinite(cost):
                continue
            option = (cost - costs[b], b, pos, cost)
            if best is None or option < best:
                best = option
    return best


def insert_greedy(ev, partial, costs, removed, rng):
    order = list(removed)
    rng.shuffle(order)
    for vessel in order:
        option = _best_position(ev, partial, costs, vessel)
        if option is None:
            return None
        _, b, pos, cost = option
        partial[b].insert(pos, vessel)
        costs[b] = cost
    return partial, costs


def insert_regret(ev, partial, costs, removed, rng):
    pending = list(removed)
    while pending:
        candidates = []
        for vessel in pending:
            by_berth = []
            for b in ev.inst.eligible[vessel]:
                queue = partial[b]
                best_in_berth = None
                for pos in range(len(queue) + 1):
                    cost = ev.berth(queue[:pos] + [vessel] + queue[pos:], b)
                    if not math.isfinite(cost):
                        continue
                    option = (cost - costs[b], b, pos, cost)
                    if best_in_berth is None or option < best_in_berth:
                        best_in_berth = option
                if best_in_berth is not None:
                    by_berth.append(best_in_berth)
            if not by_berth:
                return None
            by_berth.sort()
            best_option = by_berth[0]
            second = by_berth[1][0] if len(by_berth) > 1 else math.inf
            regret = second - best_option[0]
            candidates.append((regret, -best_option[0], -vessel,
                               vessel, best_option))
        _, _, _, vessel, (_, b, pos, cost) = max(candidates)
        partial[b].insert(pos, vessel)
        costs[b] = cost
        pending.remove(vessel)
    return partial, costs


POINTS_NEW_BEST = 33
POINTS_IMPROVED = 9
POINTS_ACCEPTED = 13
MIN_WEIGHT = 0.05
ALNS_COOLING = 0.99975 ** 25000


@dataclass
class Operator:
    function: object
    weight: float = 1.0
    points: float = 0.0
    uses: int = 0


def _draw(operators, rng):
    if len(operators) == 1:
        return operators[0]
    target = rng.random() * sum(op.weight for op in operators)
    cumulative = 0.0
    for op in operators[:-1]:
        cumulative += op.weight
        if target <= cumulative:
            return op
    return operators[-1]


def _update_weights(operators, rho):
    for op in operators:
        if op.uses:
            op.weight = max(MIN_WEIGHT,
                            (1 - rho) * op.weight + rho * (op.points / op.uses))
        op.points = 0.0
        op.uses = 0


def _destroy_and_repair(inst, budget, seed, k_min, k_max, removals, insertions,
                        initial_temperature, cooling, segment_size, rho,
                        schedule, cooling_steps, trajectory=None, unit="function"):
    rng = random.Random(seed)
    cpu_start = time.process_time()
    ev = Evaluator(inst, budget, unit)

    current = fcfs(inst)
    cost_map = ev.berths(current)
    ev.consume()
    costs = [cost_map[j] for j in range(inst.n_berths)]
    current_cost = sum(costs)
    initial_cost = current_cost
    best, best_cost = copy_solution(current), current_cost
    visited = {tuple(map(tuple, current))}
    t0 = initial_temperature(initial_cost)

    iterations = 0
    convergence = [(0, ev.spent, best_cost)]
    k_upper = min(k_max, inst.n_vessels - 1)
    k_lower = min(k_min, k_upper)

    while ev.has_budget():
        removal_op = _draw(removals, rng)
        insertion_op = _draw(insertions, rng)
        k = rng.randint(k_lower, k_upper)

        try:
            partial, removed, affected = removal_op.function(ev, current, k, rng)
            partial_costs = list(costs)
            for b, value in ev.berths(partial, affected).items():
                partial_costs[b] = value
            rebuilt = insertion_op.function(ev, partial, partial_costs, removed, rng)
            ev.consume()
        except BudgetExhausted:
            break
        points = 0.0
        if rebuilt is not None:
            new, new_costs = rebuilt
            new_cost = sum(new_costs)
            if new_cost < best_cost:
                best, best_cost = copy_solution(new), new_cost
                convergence.append((iterations + 1, ev.spent, best_cost))
                accept, points = True, POINTS_NEW_BEST
            elif new_cost < current_cost:
                accept, points = True, POINTS_IMPROVED
            else:
                temperature = stepped_temperature(
                    schedule, t0, t0 * cooling, ev.spent / ev.budget, cooling_steps)
                accept = rng.random() < math.exp((current_cost - new_cost) / temperature)
                points = POINTS_ACCEPTED
            if accept:
                key = tuple(map(tuple, new))
                if key in visited and points != POINTS_NEW_BEST:
                    points = 0.0
                visited.add(key)
                current, costs, current_cost = new, new_costs, new_cost
            else:
                points = 0.0
        if trajectory is not None:
            trajectory.append((iterations + 1, current_cost))

        for op in (removal_op, insertion_op):
            op.points += points
            op.uses += 1
        iterations += 1
        if iterations % segment_size == 0:
            _update_weights(removals, rho)
            _update_weights(insertions, rho)

    convergence.append((iterations, ev.spent, best_cost))
    return Result(
        cost=best_cost,
        queues=best,
        function_evals=ev.function_evals,
        cpu_seconds=time.process_time() - cpu_start,
        initial_cost=initial_cost,
        extra={"iterations": iterations,
               "iteration_unit": "destroy and repair",
               "convergence": convergence,
               "berth_evals": ev.berth_evals},
    )


def alns(inst, budget, seed, k_min, k_max, w, segment_size, rho,
         schedule, cooling_steps, trajectory=None, unit="function"):
    removals = [Operator(remove_random), Operator(remove_worst),
                Operator(remove_block), Operator(remove_related)]
    insertions = [Operator(insert_greedy), Operator(insert_regret)]
    return _destroy_and_repair(
        inst, budget, seed, k_min, k_max, removals, insertions,
        lambda initial_cost: w * initial_cost / math.log(2),
        ALNS_COOLING, segment_size, rho, schedule, cooling_steps, trajectory, unit)


def iterated_greedy(inst, budget, seed, k_min, k_max, temp_ratio,
                    trajectory=None, unit="function"):
    mean_duration = statistics.fmean(
        inst.p_ij[i][j]
        for i in range(inst.n_vessels) for j in inst.eligible[i])
    return _destroy_and_repair(
        inst, budget, seed, k_min, k_max,
        [Operator(remove_random)], [Operator(insert_greedy)],
        lambda _: temp_ratio * mean_duration,
        1.0, 100, 0.1, "geometric", 2, trajectory, unit)
