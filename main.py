"""Run the paper's dependence and prediction experiments and save Figures 1–11."""

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np

from ihmmpp_analysis import IHMMPPAnalysis
from metrics import (
    associated_trace, copula_l2, copula_surface, empirical_dependence, forecasts,
    frank_copula, improvement_ratio, rmse, theoretical_dependence,
)
from paper_settings import DEPENDENCE, FORECAST, LAMBDAS_DEMO, LAMBDA_BELLCORE, Q_BELLCORE, Q_DEMO
from simulator import MMPP_Simulator
from visualization import copula_contours, introductory_figures, prediction_figure

ROOT = Path(__file__).resolve().parent
FIGURE_NAMES = (
    "arrival_counts", "covariance", "adjacent_scatter", "joint_histograms",
    "bellcore_copulas", "bellcore_prediction", "associated_prediction",
    "aggregate_lag1_copulas", "aggregate_lag1_prediction",
    "aggregate_lag2_copulas", "aggregate_lag2_prediction",
)


def save_figure(output_dir, number, figure):
    """Save and close one numbered Matplotlib figure."""
    import matplotlib.pyplot as plt

    figure.savefig(output_dir / f"figure_{number:02d}_{FIGURE_NAMES[number-1]}.png", dpi=140)
    plt.close(figure)


def comparison_row(case, table, statistic, metric, value, reference):
    """Build a comparison row, leaving unpublished reference values blank."""
    return {
        "case": case, "paper_table": table, "statistic": statistic, "metric": metric,
        "computed": value, "paper": reference,
        "difference": value - reference if reference is not None and value is not None else None,
    }


def score_case(A, M, O, lag, case, tables, figures, output_dir, associated=False):
    """Evaluate dependence and forecast metrics, then save the case's figures.

    :param A: Count trace in chronological order.
    :param M: Theoretical marginal CDF on the full count grid.
    :param O: Theoretical lag-specific joint CDF on the same grid.
    :param lag: Prediction horizon in slots.
    :param case: Case name used in CSV rows and figure titles.
    :param tables: Paper dependence and forecast table identifiers.
    :param figures: Contour figure number (or None) and prediction figure number.
    :param output_dir: Directory for generated figures.
    :param associated: Evaluate the log2-associated trace.
    :return: Computed and published metric rows.
    """
    dependence_table, forecast_table = tables
    contour_number, prediction_number = figures
    observed = associated_trace(A) if associated else A
    theory = theoretical_dependence(M, O)
    if associated:
        theory["pearson_rho"] = None
    empirical = empirical_dependence(observed[:-lag], observed[lag:])
    rows = [
        comparison_row(case, dependence_table, kind, name, value, reference)
        for kind, result, references in zip(("theory", "empirical"), (theory, empirical),
                                            DEPENDENCE[dependence_table])
        for (name, value), reference in zip(result.items(), references)
    ]

    rmse_by_method = {}
    for row, share in enumerate((0.5, 0.6, 0.7, 0.8, 0.9)):
        indices, theta, predictions = forecasts(A, M, O, lag, share, associated=associated)
        actual = observed[indices]
        for column, (method, prediction) in enumerate(predictions.items()):
            value = rmse(actual, prediction)
            rmse_by_method.setdefault(method, []).append(value)
            rows.append(comparison_row(case, forecast_table, f"train_{share:.0%}",
                                       f"rmse_{method}", value, FORECAST[forecast_table][row][column]))
        if share == 0.8:
            ylabel = "log2 arrival count" if associated else "Arrival count"
            save_figure(output_dir, prediction_number, prediction_figure(
                indices, actual, predictions["theoretical"], f"{case}: final 20% predictions", ylabel
            ))
            if contour_number is not None:
                u = np.linspace(0, 1, 101)
                C = copula_surface(M, O, u)
                fitted = frank_copula(u[:, None], u[None, :], theta)
                save_figure(output_dir, contour_number, copula_contours(u, C, fitted, theta, case))
                l2_paper = {5: 0.0173, 8: 0.0100, 10: 0.0045}[contour_number]
                rows.append(comparison_row(case, None, "train_80%", "copula_l2",
                                           copula_l2(C, fitted), l2_paper))
                rows.append(comparison_row(case, None, "train_80%", "frank_theta", theta, None))

    averages = {method: float(np.mean(values)) for method, values in rmse_by_method.items()}
    for column, (method, value) in enumerate(averages.items()):
        rows.append(comparison_row(case, forecast_table, "all_splits", f"armse_{method}",
                                   value, FORECAST[forecast_table][5][column]))
        if method != "lpc1":
            rows.append(comparison_row(case, forecast_table, "all_splits", f"improvement_pct_{method}",
                                       improvement_ratio(value, averages["lpc1"]),
                                       FORECAST[forecast_table][6][column]))
    return rows


def run_experiments(
    output_dir=ROOT / "results", *, a_hat=2000, seed=123, demo_slots=20_000,
    aggregate_slots=7200, bellcore_path=ROOT / "data" / "bc_paug89_counts.csv",
):
    """Run the paper cases and write the figures and a comparison CSV.

    :param output_dir: Directory for generated PNG and CSV files.
    :param a_hat: Exclusive aggregate count threshold, as in Algorithm 1.
    :param seed: Reproducible starting seed for simulated traces.
    :param demo_slots: Number of slots per Section 3.2 illustrative trace.
    :param aggregate_slots: Number of one-second slots in the aggregate trace.
    :param bellcore_path: CSV with a count column for the real one-second trace.
    :return: Metric rows also written to metrics.csv.
    """
    if a_hat < 2 or demo_slots < 21 or aggregate_slots < 30:
        raise ValueError("Use a_hat >= 2, demo_slots >= 21, and aggregate_slots >= 30.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    simulators = [MMPP_Simulator(Q_DEMO, rates, delta=0.1) for rates in LAMBDAS_DEMO]
    traces = [sim.simulate_trace(demo_slots, seed=seed+i)[1] for i, sim in enumerate(simulators)]
    for number, figure in introductory_figures(traces, simulators, np.arange(1, 21), 500).items():
        save_figure(output_dir, number, figure)

    simulator = MMPP_Simulator(Q_BELLCORE, LAMBDA_BELLCORE, delta=1.0)
    A = np.loadtxt(bellcore_path, dtype=int, delimiter=",", skiprows=1, ndmin=1)
    if A.ndim != 1 or A.size < 30 or np.any(A < 0):
        raise ValueError("Bellcore CSV must contain at least 30 nonnegative counts.")
    # The final archived second is incomplete. The bundled CSV only keeps full seconds.
    real = IHMMPPAnalysis(simulator, np.arange(max(1200, int(A.max())+1)), l=1)
    M, O = real.theoretical_cdfs()
    rows = score_case(A, M, O, 1, "Bellcore BC-pAug89", ("II", "III"), (5, 6), output_dir)
    rows += score_case(
        A, M, O, 1, "Bellcore associated trace", ("IV", "V"), (None, 7),
        output_dir, associated=True,
    )
    del M, O

    aggregate = IHMMPPAnalysis(simulator, np.arange(a_hat), l=3)
    A_l = aggregate.simulate_counts(aggregate_slots, seed=seed)
    for lag, tables, figures in ((1, ("VI", "VII"), (8, 9)), (2, ("VIII", "IX"), (10, 11))):
        M, O = aggregate.theoretical_cdfs(lag=lag)
        rows += score_case(A_l, M, O, lag, f"3-IHMMPP, lag {lag}", tables, figures, output_dir)
        rows.append(comparison_row(f"3-IHMMPP, lag {lag}", None, "grid",
                                   f"O3_at_{a_hat-1}", float(O[-1, -1]), None))
        rows.append(comparison_row(f"3-IHMMPP, lag {lag}", None, "grid",
                                   "observed_above_grid", int(np.count_nonzero(A_l >= a_hat)), None))
        del M, O

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: Optional[list[str]] = None):
    """Parse command-line options and run the experiment suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--bellcore-path", type=Path, default=ROOT / "data" / "bc_paug89_counts.csv")
    parser.add_argument("--a-hat", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--demo-slots", type=int, default=20_000)
    parser.add_argument("--aggregate-slots", type=int, default=7200)
    rows = run_experiments(**vars(parser.parse_args(argv)))
    print(f"Saved 11 figures and {len(rows)} metric rows.")


if __name__ == "__main__":
    main()
