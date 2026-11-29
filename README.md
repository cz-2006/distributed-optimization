# Distributed Optimization Algorithms

Course project on distributed optimization algorithms.

Project requirements, decisions, progress, and pending questions are maintained in [项目记录](PROJECT_LOG.md).

Math in the algorithm documents uses `$...$` for inline formulas and `$$...$$` for display formulas, compatible with VS Code's built-in Markdown preview. Keep `markdown.math.enabled` enabled (the default). Algorithm pseudocode follows the course example with explicit inputs/outputs, numbered steps and aligned math; actual program snippets use code blocks.

## Topics

- `proximal-gradient/`: distributed proximal-gradient methods for sparse optimization, with FISTA as the accelerated comparison.
- `linear-programming-simplex-methods/`: revised-simplex methods and block-structured distributed variants for linear programming.

Each topic contains its algorithm description, implementation, reproducible experiment configuration, result tables, and vector PDF figures.

## Status

The project uses synthetic Lasso and resource-allocation LP instances; public benchmark integration has been cancelled. All 72 small/medium repeated runs reached their targets and passed verification. The configuration is in [experiments/synthetic.json](experiments/synthetic.json). Formal large experiments require explicit user approval before running.

## Repeated synthetic experiments

The two sizes per topic, two methods, P=1/2/4 and three timing repeats give 72 runs. All comparisons use fixed instances and initializations. Methods and process counts are interleaved within each repetition, with serial experiment execution and one BLAS thread per process.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest tests -q -p no:cacheprovider
python run_experiments.py
python analyze_experiments.py --previews
```

Finish correctness tests before starting timings. The experiment runner preserves existing output; `--resume` skips saved runs only when config and solver/instrumentation source hashes match. It excludes the large sizes. Analysis only reads saved runs and does not solve again.

Results: [experiment report](results/synthetic-formal/report.md), [summary CSV](results/synthetic-formal/summary.csv), [1f vector PDF](results/synthetic-formal/1f_results.pdf), [2d vector PDF](results/synthetic-formal/2d_results.pdf). The report separates solve time from initialization and distinguishes timing repeats from independent data instances. Each curve is an actual run at the median observed target time; error bars show the min–max range of three repeats.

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
