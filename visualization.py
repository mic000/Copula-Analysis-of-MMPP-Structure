"""Draw the eleven figures in the order used in the MMPP copula paper."""

import matplotlib.pyplot as plt
import numpy as np

from metrics import arrival_covariance, model_covariance


def introductory_figures(traces, simulators, lags, plot_slots):
    """Create Figures 1–4 for the two arrival-rate configurations.

    :param traces: Two arrays of simulated slot counts.
    :param simulators: Corresponding slotted MMPP models.
    :param lags: Positive covariance lags.
    :param plot_slots: Maximum number of slots in the arrival-count time series.
    :return: Dictionary mapping figure numbers to Matplotlib figures.
    """
    labels = ["Trace 1, rates (2, 200)", "Trace 2, rates (200, 2)"]
    fig1, axes1 = plt.subplots(2, 1, figsize=(9, 5), layout="constrained")
    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig3 = plt.figure(figsize=(10, 5), layout="constrained")
    grid = fig3.add_gridspec(2, 4, height_ratios=[1, 4], width_ratios=[4, 1, 4, 1])
    fig4 = plt.figure(figsize=(10, 8), layout="constrained")
    for j, (A, sim, label) in enumerate(zip(traces, simulators, labels)):
        axes1[j].plot(A[:plot_slots], lw=0.8)
        axes1[j].set(title=label, xlabel="Slot", ylabel="Arrivals")
        axes2[j].plot(lags, model_covariance(sim, lags), label="Theoretical")
        axes2[j].plot(lags, arrival_covariance(A, lags), "--", label="Empirical")
        axes2[j].set(title=label, xlabel="Lag (slots)", ylabel="Covariance")
        axes2[j].legend()

        x, y = A[:-1], A[1:]
        scatter = fig3.add_subplot(grid[1, 2*j])
        top = fig3.add_subplot(grid[0, 2*j], sharex=scatter)
        side = fig3.add_subplot(grid[1, 2*j+1], sharey=scatter)
        scatter.scatter(x, y, s=5, alpha=0.18)
        scatter.set(xlabel="Current count", ylabel="Next count")
        top.hist(x, bins=25)
        top.set_title(label)
        top.tick_params(labelbottom=False)
        side.hist(y, bins=25, orientation="horizontal")
        side.tick_params(labelleft=False)

        counts, edges_x, edges_y = np.histogram2d(x, y, bins=24)
        X, Y = np.meshgrid(edges_x[:-1], edges_y[:-1], indexing="ij")
        surface = fig4.add_subplot(2, 2, j+1, projection="3d")
        surface.plot_surface(X, Y, counts, cmap="viridis")
        surface.set(title=label, xlabel="Current count", ylabel="Next count", zlabel="Frequency")
        heat = fig4.add_subplot(2, 2, j+3)
        image = heat.pcolormesh(edges_x, edges_y, counts.T, cmap="viridis")
        heat.set(xlabel="Current count", ylabel="Next count")
        fig4.colorbar(image, ax=heat, label="Frequency")
    for fig, title in zip((fig1, fig2, fig3, fig4), (
        "Arrival count traces", "Theoretical and empirical covariance",
        "Adjacent counts and marginal histograms", "Bivariate frequencies",
    )):
        fig.suptitle(title)
    return dict(enumerate((fig1, fig2, fig3, fig4), start=1))


def copula_contours(u, C, fitted, theta, title):
    """Draw paper-style side-by-side theoretical and Frank contours.

    :param u: Common probability axis.
    :param C: Theoretical copula surface with u on rows and v on columns.
    :param fitted: Frank copula surface on the same lattice.
    :param theta: Fit parameter reported in the panel title.
    :param title: Figure heading identifying the trace and lag.
    :return: Matplotlib figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    levels = np.arange(0.1, 1.0, 0.1)
    for ax, surface, label in zip(axes, (C, fitted), ("Theoretical", f"Frank, theta={theta:.3f}")):
        lines = ax.contour(u, u, surface.T, levels=levels, cmap="viridis")
        ax.clabel(lines, inline=True, fontsize=8, fmt="%.1f")
        ax.set(title=label, xlabel="u", ylabel="v", aspect="equal")
    fig.suptitle(title)
    return fig


def prediction_figure(indices, actual, predicted, title, ylabel):
    """Draw actual and theoretical-copula predictions across the test set.

    :param indices: Chronological held-out slot indices.
    :param actual: Actual counts or associated values at those slots.
    :param predicted: Theoretical-copula forecasts for those slots.
    :param title: Figure heading.
    :param ylabel: Unit of the plotted observations.
    :return: Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
    ax.plot(indices, actual, lw=0.85, label="Observed")
    ax.plot(indices, predicted, lw=0.8, alpha=0.8, label="Theoretical copula")
    ax.set(title=title, xlabel="Test slot", ylabel=ylabel)
    ax.legend()
    return fig
