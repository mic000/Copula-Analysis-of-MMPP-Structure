"""Run the course experiments and write reproducible tables and figures beside this file."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from mmpp.ihmmpp_analysis import IHMMPPAnalysis
from mmpp.simulator import MMPP_Simulator

OUTPUT = Path(__file__).resolve().parent / "outputs"
LAMBDA = (2, 12)
Q = np.array([[-0.08, 0.08], [0.12, -0.12]])
DELTA = 1.0
L = 3
N = 20_000
TRAIN = 12_000
GRID = np.arange(81)
CONFIGS = {"slow": 1, "fast": 4}
METRICS = {
    "marginal_ks": "Marginal CDF distance",
    "joint_ks": "Lag-one joint CDF distance",
    "oracle_rmse": "Known-model RMSE",
    "empirical_rmse": "Empirical conditional RMSE",
    "baseline_rmse": "Training-mean RMSE",
    "empirical_gain": "Paired RMSE reduction",
}


def write_csv(name, rows):
    """Save a nonempty sequence of dictionaries as a CSV in the output directory."""
    with (OUTPUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def joint_counts(x, y):
    """Tabulate adjacent count pairs with separate overflow bins in both dimensions."""
    size = len(GRID) + 1
    indices = np.minimum(x, size - 1) * size + np.minimum(y, size - 1)
    return np.bincount(indices, minlength=size**2).reshape(size, size)


def evaluate(analysis, M, O, seed):
    """Simulate one trace and return its metrics and held-out CDF estimates."""
    A = analysis.simulate_counts(N, seed=seed)
    train, test = A[:TRAIN], A[TRAIN:]
    train_x, train_y = train[:-1], train[1:]
    size = len(GRID) + 1
    train_bins = np.minimum(train_x, size - 1)
    totals = np.bincount(train_bins, weights=train_y, minlength=size)
    counts = np.bincount(train_bins, minlength=size)
    baseline = train.mean()
    fitted = np.divide(totals, counts, out=np.full(size, baseline), where=counts > 0)

    mass = np.diff(np.diff(np.pad(O, ((1, 0), (1, 0))), axis=0), axis=1).clip(min=0)
    row_mass = mass.sum(axis=1)
    known = np.divide(mass @ GRID, row_mass, out=np.full(len(GRID), baseline),
                      where=row_mass > 1e-12)
    known = np.append(known, baseline)
    bins = np.minimum(test[:-1], size - 1)
    errors = np.sqrt(np.mean((np.array([known[bins], fitted[bins],
                                       np.full(len(bins), baseline)]) - test[1:])**2, axis=1))

    M_hat = np.bincount(np.minimum(test, size - 1), minlength=size).cumsum()[:-1] / len(test)
    O_hat = joint_counts(test[:-1], test[1:]).cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    O_hat = O_hat / len(bins)
    values = [np.max(np.abs(M_hat - M)), np.max(np.abs(O_hat - O)),
              *errors, errors[2] - errors[1]]
    return dict(zip(METRICS, values)), M_hat, O_hat


def summarize(rows):
    """Compute a two-sided Student t interval from independent run-level values."""
    values = np.asarray(rows)
    mean = values.mean()
    half = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return dict(mean=mean, lower_95=mean - half, upper_95=mean + half)


def plot_distributions(config, M, O, M_hat, O_hat):
    """Plot marginal CDF lines and lag-one joint CDF heatmaps on matching scales."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    axes[0].plot(GRID, M, label="Theoretical")
    axes[0].plot(GRID, M_hat, "--", label="Empirical")
    axes[0].set(xlabel="Count", ylabel="CDF", title="Marginal CDF")
    axes[0].legend()
    for ax, matrix, title in zip(axes[1:], (O, O_hat), ("Theoretical joint CDF", "Empirical joint CDF")):
        heatmap = ax.imshow(matrix.T, origin="lower", vmin=0, vmax=1,
                            extent=(-0.5, 80.5, -0.5, 80.5))
        ax.set(xlabel="Count at slot i", ylabel="Count at slot i+1", title=title)
    fig.colorbar(heatmap, ax=axes[1:], shrink=0.8)
    fig.savefig(OUTPUT / f"{config}_distributions.png", dpi=150)
    plt.close(fig)


def plot_forecasts(summary):
    """Plot mean held-out prediction RMSE and its 95% interval for each batch."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained", sharey=True)
    keys = ["oracle_rmse", "empirical_rmse", "baseline_rmse"]
    for ax, config in zip(axes, CONFIGS):
        for offset, batch in [(-0.12, "primary"), (0.12, "validation")]:
            records = {r["metric"]: r for r in summary if r["config"] == config and r["batch"] == batch}
            means = np.array([records[key]["mean"] for key in keys])
            margins = means - [records[key]["lower_95"] for key in keys]
            ax.errorbar(np.arange(3) + offset, means, yerr=margins, fmt="o", capsize=4, label=batch)
        ax.set_xticks(range(3), ["Known model", "Empirical", "Train mean"])
        ax.set(title=config.capitalize(), ylabel="Test RMSE (counts)")
        ax.legend()
    fig.savefig(OUTPUT / "forecast_rmse.png", dpi=150)
    plt.close(fig)



def write_report_tables(samples, summary):
    """Render the introductory trace and run summaries as LaTeX tables."""
    row_end = r" \\"
    lines = [r"\begin{center}", r"\begin{tabular}{lrrrrrrrrrrrr}", r"\toprule"]
    for key in ("slot", "state", "count"):
        lines.append(" & ".join([key.capitalize(), *(str(row[key]) for row in samples)]) + row_end)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
    (OUTPUT / "report_example.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for config in CONFIGS:
        lines.extend([r"\begin{center}", r"\begin{tabular}{lcc}", r"\toprule",
                      config.capitalize() + " switching & Primary & Validation" + row_end, r"\midrule"])
        for key, label in METRICS.items():
            cells = [
                f"{row['mean']:.3f} [{row['lower_95']:.3f}, {row['upper_95']:.3f}]"
                for row in summary if row["config"] == config and row["metric"] == key
            ]
            lines.append(" & ".join([label, *cells]) + row_end)
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
    (OUTPUT / "report_tables.tex").write_text("\n".join(lines) + "\n")


def main():
    """Generate the single-layer example, 32 independent runs, summaries, and figures."""
    OUTPUT.mkdir(exist_ok=True)
    sim = MMPP_Simulator(Q, LAMBDA, DELTA)
    states, counts = sim.simulate_trace(12, seed=123)
    samples = [
        dict(slot=i, state=j + 1, count=a) for i, (j, a) in enumerate(zip(states, counts), 1)
    ]
    write_csv("single_layer.csv", samples)

    runs, summary, tables = [], [], {}
    for index, (config, scale) in enumerate(CONFIGS.items()):
        analysis = IHMMPPAnalysis(MMPP_Simulator(scale * Q, LAMBDA, DELTA), GRID, l=L)
        M, O = analysis.theoretical_cdfs()
        if 1 - M[-1] > 1e-8 or 1 - O[-1, -1] > 1e-8:
            raise ValueError(f"Increase the count grid for {config}.")
        for batch_index, batch in enumerate(("primary", "validation")):
            estimates = []
            start = 1001 + 1000 * index + 100 * batch_index
            for seed in range(start, start + 8):
                values, M_hat, O_hat = evaluate(analysis, M, O, seed)
                runs.append(dict(config=config, batch=batch, seed=seed, **values))
                estimates.append((M_hat, O_hat))
            for key in METRICS:
                summary.append(dict(config=config, batch=batch, metric=key, n=len(estimates),
                                    **summarize([r[key] for r in runs[-len(estimates):]])))
            M_avg = np.mean([m for m, _ in estimates], axis=0)
            O_avg = np.mean([o for _, o in estimates], axis=0)
            tables[f"{config}_{batch}_marginal"] = np.column_stack((GRID, M, M_avg))
            tables[f"{config}_{batch}_joint"] = np.stack((O, O_avg))
            if batch == "primary":
                plot_distributions(config, M, O, M_avg, O_avg)

    write_csv("runs.csv", runs)
    write_csv("summary.csv", summary)
    np.savez_compressed(OUTPUT / "distributions.npz", grid=GRID, **tables)
    plot_forecasts(summary)
    write_report_tables(samples, summary)


if __name__ == "__main__":
    main()
