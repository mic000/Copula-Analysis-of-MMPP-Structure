# CSC 546 course report

This study uses the shared MMPP simulator and theoretical CDF implementation.
The experiment, outputs, and report source live in this directory.

From the repository root, using a Python environment with the repository's
requirements installed, run:

```sh
python -m course_report.run_study
cd course_report
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

| File | Contents |
|---|---|
| `outputs/single_layer.csv` | Twelve slots for the introductory single-layer example |
| `outputs/runs.csv` | One row per configuration, batch, and seed |
| `outputs/summary.csv` | Run-level means and two-sided 95% Student t intervals |
| `outputs/distributions.npz` | Theoretical and batch-average empirical CDF arrays |
| `outputs/*_distributions.png` | Marginal CDF lines and lag-one joint CDF heatmaps |
| `outputs/forecast_rmse.png` | Test RMSE means and 95% intervals for both batches |
| `report.tex` | Course report source |

In the NumPy archive, each `*_marginal` array has three columns (count,
theoretical CDF, empirical CDF). Each `*_joint` array has shape `(2, 81, 81)`,
with the theoretical matrix first and empirical matrix second. Rows index
the earlier slot's count and columns index the next slot's count. The primary
and validation batches use disjoint seeds for each configuration.
