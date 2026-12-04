# Copula Analysis of Temporal Dependence in an MMPP

This directory is the starting point for the Python reimplementation of the MMPP copula analysis project.

Target interpreter: Python 3.12.8.

Record each completed change, including setup, implementation, and bug fixes, in a separate local Git commit. Keep commits scoped to this directory.

Write a docstring for every Python module, class, function, and method,
including constructors.

See [MODEL.md](MODEL.md) for the simulation assumptions and trace layout.
Install dependencies with `python3 -m pip install -r requirements.txt`.

## Run the paper experiments

```sh
python -m pip install -r requirements.txt
python main.py
```

The command uses the bundled Bellcore counts and writes Figures 1–11 plus a
comparison table to `results/`. Adjust the experiment with `python main.py
--help`. Open `main.ipynb` and run all cells to regenerate and display the same
outputs. The notebook uses the kernel's Python if the project dependencies are
available and checks the project's virtual environment otherwise.

- `main.py`: experiment settings, data loading, execution, and CSV output.
- `metrics.py`: covariance, Kendall, Spearman, Pearson, finite tail measures,
  Frank fitting, copula L2 distance, RMSE, aRMSE and improvement over LPC(1).
- `visualization.py`: the eleven numbered paper figures.
- `ihmmpp_analysis.py`: theoretical and empirical copulas for a configurable lag.

The paper's section 7.1 fits on the first 50%, 60%, 70%, 80%, or 90% of the
trace and scores held-out target slots. Improvements use LPC(1) as the benchmark.
The split's first target can use the preceding observed slots as predictors.

Algorithm 1's a-hat is an exclusive count threshold. The default aggregate
copula grid is 0–1999. The CSV reports the number of observations above the
modeled grid. For an out-of-grid current count, forecasting uses the largest
available count row. The paper's original aggregate random streams are
unavailable; each constituent is simulated with a child stream from seed 123.
The two-state illustration uses 0.1-second slots.

Theoretical copula measures use bilinear extension of the discrete grid.
Empirical tails use average ranks and finite thresholds. The reported
theoretical Pearson is computed from the truncated slotted-model joint mass.
Frank uses rank maximum pseudo-likelihood, and its predictions follow the
paper's density-times-marginal-mass formulas. The associated trace uses log2,
with zero predictions mapped to zero to keep the transform finite. Reference
values are transcribed from Tables II–IX and the copula captions/text; a
difference column is provided where the paper reports a corresponding value.
