# bap-metaheuristics

Metaheuristics for the discrete and dynamic Berth Allocation Problem (BAP), minimizing total service time, evaluated on the I2 and I3 instances of Cordeau et al. (2005).

Methods: standard and tuned simulated annealing, iterated greedy, ALNS, genetic algorithm (plain, memetic, and with final local search) and pure local search. All methods share the same evaluator and the same budget, counted either in function evaluations or in berth evaluations.

Pure Python 3, standard library only. `matplotlib` is needed for the figures.

## Layout

| Path | Content |
| --- | --- |
| `src/evaluator.py` | Instance model, solution evaluation, FCFS, evaluation budget |
| `src/annealing.py` | Simulated annealing with restarts and cooling schedules |
| `src/destroy_repair.py` | Iterated greedy and ALNS |
| `src/genetic.py` | Genetic algorithm, memetic variant, local search |
| `src/instances.py` | Instance and best-known-solution loading |
| `src/experiment.py` | Experiment stages (schedules, tuning, test, budget, convergence) |
| `src/analysis.py` | Tables, Friedman and Wilcoxon tests, figures |
| `src/trajectory.py` | Search trajectory plots |
| `tests/sanity_checks.py` | Self-checks against brute force on small instances |
| `tools/convert_cordeau.py` | Converts the original Cordeau files to the JSON format used here |

## Data

The Cordeau et al. instances are not included, because they are not mine to redistribute. Obtain them from the authors and place `I2.zip` and `I3.zip` in `data/original/`, then run:

```
python tools/convert_cordeau.py
```

This writes one JSON file per instance to `data/cordeau/instances/`. Each file has `id`, `vessels` (`name`, `arrival`, `original_window_end`), `berths` (`name`, `start`, `end`) and `p_ij` (processing time of vessel i at berth j, `null` if not allowed).

You also need `data/cordeau/bks.json` with the optimal values, in the format:

```
{"I2": {"25x5": [10 values], "25x7": [...], "25x10": [...], "35x7": [...], "35x10": [...]},
 "I3": [30 values]}
```

## Running

```
python tests/sanity_checks.py
python src/experiment.py schedules --unit berth
python src/experiment.py tune --unit berth
python src/experiment.py test --unit berth
python src/experiment.py budget --unit berth
python src/experiment.py convergence --unit berth
python src/analysis.py results/berth_evals berth
python src/trajectory.py berth
```

`--unit` is `function` (100,000 function evaluations) or `berth` (1,000,000 berth evaluations). The default is `function`. Results go to `results/function_evals` or `results/berth_evals`. Run `schedules` before `tune`, and `tune` before `test`, `budget` and `convergence`. The first four stages resume from the CSV if interrupted; `convergence` does not.

## License

MIT. See `LICENSE`.
