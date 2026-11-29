# Distributed Optimization Algorithms

Course project on distributed optimization algorithms.

Project requirements, decisions, progress, and pending questions are maintained in [项目记录](PROJECT_LOG.md).

## Topics

- `proximal-gradient/`: distributed proximal-gradient methods for sparse optimization, with FISTA as the accelerated comparison.
- `linear-programming-simplex-methods/`: revised-simplex methods and block-structured distributed variants for linear programming.

Each topic contains its algorithm description, implementation, reproducible experiment configuration, result tables, and vector PDF figures.

## Status

First-stage implementations and bounded synthetic pilots are complete. Formal large experiments require explicit user approval before running. Public RCV1/Netlib integration remains a later stage.

## Run the current stage

Use Python 3.10+ with the dependencies in `requirements.txt`. From this directory:

```powershell
python -m pytest tests -q
python run_pilot.py --stage medium --processes 1 2 4 --seconds 8
python run_pilot.py --stage medium --processes 2 --seconds 15 --calibrate
```

Recorded output directories are protected against overwriting. The two pilot commands have already been run; inspect their saved results rather than rerunning them. The runner has no large-experiment mode. A one-off calibration increases iteration caps while retaining the same medium-size data and short time budget.

See [first-stage results and limitations](PILOT_REPORT.md), [pilot summary](results/pilot-medium/summary.csv), and [calibration summary](results/pilot-medium-calibration/summary.csv). Each result directory includes full convergence histories in JSON and two vector PDF reports covering the three required views. The initial pilot reports now separate process counts onto individual pages for readability; the old single-page versions are archived. Each configuration has only one timing observation.

To redraw saved histories without rerunning experiments: `python replot_pilots.py --directory results/pilot-medium`.

P means compute workers, with one additional coordinator. All variants use persistent `spawn` workers and one BLAS thread per process. Initialization/data distribution, iterative solve time, sampled process memory, synchronization and logical numeric payload are recorded separately. The current single-machine communication uses pipes.
