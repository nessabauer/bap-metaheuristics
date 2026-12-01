import math
from dataclasses import dataclass


@dataclass
class Berth:
    start: int
    end: float


class Instance:
    def __init__(self, arrivals, berths, p_ij, name):
        self.arrivals = arrivals
        self.berths = berths
        self.p_ij = p_ij
        self.name = name
        self.n_vessels = len(arrivals)
        self.n_berths = len(berths)

        self.eligible = [
            tuple(j for j in range(self.n_berths) if p_ij[i][j] is not None)
            for i in range(self.n_vessels)
        ]


def sequence_cost(inst, sequence, j):
    p_ij = inst.p_ij
    arrivals = inst.arrivals
    berth_end = inst.berths[j].end
    free_at = inst.berths[j].start
    cost = 0
    for idx in sequence:
        p = p_ij[idx][j]
        if p is None:
            return math.inf
        arrival = arrivals[idx]
        start = arrival if arrival >= free_at else free_at
        free_at = start + p
        if free_at > berth_end:
            return math.inf
        cost += free_at - arrival
    return cost


def simulate_sequence(inst, sequence, j):
    free_at = inst.berths[j].start
    cost = 0
    timetable = []
    for idx in sequence:
        p = inst.p_ij[idx][j]
        if p is None:
            return math.inf, []
        arrival = inst.arrivals[idx]
        start = max(arrival, free_at)
        end = start + p
        if end > inst.berths[j].end:
            return math.inf, []
        cost += end - arrival
        timetable.append((idx, start, end))
        free_at = end
    return cost, timetable


def evaluate(inst, queues):
    all_items = sorted(idx for queue in queues for idx in queue)
    if len(queues) != inst.n_berths or all_items != list(range(inst.n_vessels)):
        raise ValueError(f"missing or repeated vessels in solution: {queues}")
    total = 0
    for j, queue in enumerate(queues):
        cost, _ = simulate_sequence(inst, queue, j)
        total += cost
    return total


class BudgetExhausted(RuntimeError):
    pass


def penalized_sequence_cost(inst, sequence, j):
    arrivals = inst.arrivals
    free_at = inst.berths[j].start
    cost = 0
    for idx in sequence:
        p = inst.p_ij[idx][j]
        if p is None:
            return math.inf, 0
        arrival = arrivals[idx]
        start = arrival if arrival >= free_at else free_at
        free_at = start + p
        cost += free_at - arrival
    return cost, max(0, free_at - inst.berths[j].end)


class Evaluator:
    def __init__(self, inst, budget, unit):
        self.inst = inst
        self.budget = budget
        self.unit = unit
        self.function_evals = 0
        self.berth_evals = 0

    @property
    def spent(self):
        return self.function_evals if self.unit == "function" else self.berth_evals

    def has_budget(self, amount=1):
        return self.spent + amount <= self.budget

    def consume(self, amount=1):
        if self.unit == "function" and self.function_evals + amount > self.budget:
            raise BudgetExhausted
        self.function_evals += amount

    def count_berths(self, n):
        if self.unit == "berth" and self.berth_evals + n > self.budget:
            raise BudgetExhausted
        self.berth_evals += n

    def berth(self, sequence, j):
        self.count_berths(1)
        return sequence_cost(self.inst, sequence, j)

    def berths(self, queues, indices=None):
        if indices is None:
            indices = range(self.inst.n_berths)
        self.count_berths(len(indices))
        return {j: sequence_cost(self.inst, queues[j], j) for j in indices}

    def berth_penalized(self, sequence, j):
        self.count_berths(1)
        return penalized_sequence_cost(self.inst, sequence, j)


def fcfs(inst):
    queues = [[] for _ in range(inst.n_berths)]
    free = [berth.start for berth in inst.berths]
    order = sorted(range(inst.n_vessels), key=lambda i: (inst.arrivals[i], i))
    for idx in order:
        arrival = inst.arrivals[idx]
        options = []
        for j in inst.eligible[idx]:
            start = max(arrival, free[j])
            end = start + inst.p_ij[idx][j]
            if end <= inst.berths[j].end:
                options.append((end, start - arrival, free[j], j))
        end, _, _, j = min(options)
        queues[j].append(idx)
        free[j] = end
    return queues
