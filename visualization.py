"""
Build Matplotlib figures for the MMPP copula reproduction.

Figures 1–4 visualize simulated slot counts, lag covariance, and adjacent-count
frequencies. Figures 5, 8, and 10 compare theoretical and fitted Frank copulas
with contour plots. Figures 6, 7, 9, and 11 compare observed and predicted
values with line plots. Each function returns figures for the caller to save
or display.
"""

import matplotlib.pyplot as plt
import numpy as np

from metrics import arrival_covariance, model_covariance


def introductory_figures(traces, simulators, lags, plot_slots):
    """
    Plot arrivals, covariance, and adjacent-count frequencies for two traces.

    Figure 1 contains two time-series line plots. The x-axis is the slot index
    and the y-axis is the number of arrivals in that slot.
    Figure 2 contains one covariance panel per model. Each panel plots
    theoretical covariance as a solid line and empirical covariance as a
    dashed line against lag in slots.
    Figure 3 contains one scatter plot per trace. Each point is a successive
    count pair (A_i, A_{i+1}). A vertical histogram above the scatter shows
    current counts, and a horizontal histogram to its right shows next counts.
    Figure 4 shows a 3D frequency surface above a heatmap for each trace.
    Both panels use the same two-dimensional histogram. Surface height and
    heatmap color represent the number of adjacent pairs in each bin.

    :param traces: Two one-dimensional arrays of arrival counts in time order.
        The first trace uses rates (2, 200), and the second uses (200, 2).
    :param simulators: Two slotted MMPP objects in the same order as traces.
        Each supplies the parameters for its theoretical covariance curve.
    :param lags: Positive integer offsets in slots, each shorter than both traces.
    :param plot_slots: Maximum number of leading slots shown in Figure 1.
        Figures 2–4 use the full traces.
    :return: Dictionary from paper figure numbers 1–4 to Matplotlib Figure objects.
    """
    labels = ["Trace 1, rates (2, 200)", "Trace 2, rates (200, 2)"]
    fig1, axes1 = plt.subplots(2, 1, figsize = (9, 5), layout = "constrained")
    fig2, axes2 = plt.subplots(1, 2, figsize = (10, 4), layout = "constrained")
    fig3 = plt.figure(figsize = (10, 5), layout = "constrained")
    grid = fig3.add_gridspec(2, 4, height_ratios = [1, 4], width_ratios = [4, 1, 4, 1])
    fig4 = plt.figure(figsize = (10, 8), layout="constrained")
    for j, (A, sim, label) in enumerate(zip(traces, simulators, labels)):
        axes1[j].plot(A[:plot_slots], lw = 0.8)
        axes1[j].set(title = label, xlabel = "Slot", ylabel = "Arrivals")
        axes2[j].plot(lags, model_covariance(sim, lags), label = "Theoretical")
        axes2[j].plot(lags, arrival_covariance(A, lags), "--", label = "Empirical")
        axes2[j].set(title = label, xlabel = "Lag (slots)", ylabel = "Covariance")
        axes2[j].legend()

        x, y = A[:-1], A[1:]
        scatter = fig3.add_subplot(grid[1, 2*j])
        top = fig3.add_subplot(grid[0, 2*j], sharex = scatter)
        side = fig3.add_subplot(grid[1, 2*j+1], sharey = scatter)
        scatter.scatter(x, y, s = 5, alpha = 0.18)
        scatter.set(xlabel = "Current count", ylabel = "Next count")
        top.hist(x, bins = 25)
        top.set_title(label)
        top.tick_params(labelbottom = False)
        side.hist(y, bins = 25, orientation = "horizontal")
        side.tick_params(labelleft = False)

        counts, edges_x, edges_y = np.histogram2d(x, y, bins = 24)
        X, Y = np.meshgrid(edges_x[:-1], edges_y[:-1], indexing = "ij")
        surface = fig4.add_subplot(2, 2, j + 1, projection = "3d")
        surface.plot_surface(X, Y, counts, cmap = "viridis")
        surface.set(title = label, xlabel = "Current count", ylabel = "Next count", zlabel = "Frequency")
        heat = fig4.add_subplot(2, 2, j + 3)
        image = heat.pcolormesh(edges_x, edges_y, counts.T, cmap = "viridis")
        heat.set(xlabel="Current count", ylabel = "Next count")
        fig4.colorbar(image, ax = heat, label = "Frequency")
    for fig, title in zip((fig1, fig2, fig3, fig4), (
        "Arrival count traces", "Theoretical and empirical covariance",
        "Adjacent counts and marginal histograms", "Bivariate frequencies",
    )):
        fig.suptitle(title)
    return dict(enumerate((fig1, fig2, fig3, fig4), start=1))


def copula_contours(u, C, fitted, theta, title):
    """
    Compare a theoretical copula and a fitted Frank copula with contour plots.

    The theoretical panel is on the left and the fitted Frank panel is on
    the right. Both use u on the horizontal axis and v on the vertical axis.
    A line labeled 0.5 connects coordinates where the copula value is 0.5.
    Both panels use the same contour levels from 0.1 to 0.9 so the shapes
    can be compared at the same cumulative probabilities.

    :param u: One-dimensional increasing grid of probabilities in [0, 1],
        shared by both axes and both panels.
    :param C: Square array of theoretical values. Entry C[i, j] gives
        C_l(u[i], u[j]) for the case and lag identified in title.
    :param fitted: Square array of fitted Frank values with the same shape
        and row/column convention as C.
    :param theta: Fitted Frank dependence parameter shown in the right panel.
    :param title: Overall figure heading identifying the trace and lag.
    :return: Matplotlib Figure containing the two contour panels.
    """
    fig, axes = plt.subplots(1, 2, figsize = (8, 4), layout = "constrained")
    levels = np.arange(0.1, 1.0, 0.1)

    for ax, surface, label in zip(axes, (C, fitted), ("Theoretical", f"Frank, theta = {theta:.3f}")):
        lines = ax.contour(u, u, surface.T, levels = levels, cmap = "viridis")
        ax.clabel(lines, inline=True, fontsize = 8, fmt="%.1f")
        ax.set(title = label, xlabel="u", ylabel = "v", aspect = "equal")
    fig.suptitle(title)

    return fig


def prediction_figure(indices, actual, predicted, title, ylabel):
    """
    Plot held-out observations and theoretical-copula forecasts as two lines.

    The horizontal axis shows the target slot being predicted. At each slot,
    the two lines show the observed value and the forecast for that same slot.
    The vertical axis uses the units of the supplied values, such as arrival
    count or log2 arrival count.

    :param indices: One-dimensional array of target slot indices in time order.
    :param actual: One-dimensional observations aligned with indices.
    :param predicted: One-dimensional theoretical-copula forecasts aligned
        with indices and expressed on the same scale as actual.
    :param title: Figure heading identifying the trace and prediction horizon.
    :param ylabel: Vertical-axis label for the count or transformed value.
    :return: Matplotlib Figure containing the two labeled lines and a legend.
    """
    fig, ax = plt.subplots(figsize = (10, 3.5), layout = "constrained")
    ax.plot(indices, actual, lw = 0.85, label = "Observed")
    ax.plot(indices, predicted, lw = 0.8, alpha = 0.8, label = "Theoretical copula")
    ax.set(title = title, xlabel = "Test slot", ylabel = ylabel)
    ax.legend()

    return fig
