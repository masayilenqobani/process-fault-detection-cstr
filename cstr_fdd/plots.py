"""Figures for the README (static PNGs)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

from .simulate import VARIABLE_LABELS, VARIABLES

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CRITICAL = "#d03b3b"
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
    "lines.linewidth": 1.4, "figure.dpi": 150, "axes.axisbelow": True,
})


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def process_diagram(path):
    """Simplified P&ID of the reactor, jacket and temperature control loop."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((3.0, 1.0), 3.0, 3.6, boxstyle="round,pad=0.05,rounding_size=0.4",
                                fc="#cde2fb", ec=SERIES[0], lw=1.6))
    ax.add_patch(FancyBboxPatch((3.25, 1.25), 2.5, 3.1, boxstyle="round,pad=0.05,rounding_size=0.3",
                                fc=SURFACE, ec=SERIES[0], lw=1.2))
    ax.text(4.5, 2.9, "CSTR\nA → B\n(exothermic)", ha="center", va="center", fontsize=10, color=TEXT)
    ax.text(6.15, 4.75, "cooling jacket", fontsize=8, color=SERIES[0])

    def arrow(x0, y0, x1, y1, color=TEXT2, style="-|>", lw=1.4, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12,
                                     color=color, lw=lw, linestyle=ls))

    arrow(0.6, 4.2, 3.25, 4.2)
    ax.text(0.6, 4.4, "Feed: F, T0, CA0", fontsize=8, color=TEXT)
    arrow(5.75, 1.6, 9.2, 1.6)
    ax.text(6.0, 1.75, "Product: CA, T", fontsize=8, color=TEXT)
    arrow(9.2, 0.5, 5.4, 0.5, color=SERIES[0])
    arrow(5.4, 0.5, 5.4, 1.0, color=SERIES[0])
    ax.text(5.9, 0.12, "Coolant in: Fc, Tc_in", fontsize=8, color=SERIES[0])
    arrow(3.6, 4.65, 3.6, 5.5, color=SERIES[0])
    arrow(3.6, 5.5, 0.6, 5.5, color=SERIES[0])
    ax.text(0.6, 5.65, "Coolant out: Tc", fontsize=8, color=SERIES[0])

    def instrument(x, y, tag):
        ax.add_patch(Circle((x, y), 0.32, fc=SURFACE, ec=TEXT, lw=1.1))
        ax.text(x, y, tag, ha="center", va="center", fontsize=7.5, color=TEXT)

    instrument(7.0, 3.3, "TT")
    instrument(8.5, 3.3, "TC")
    instrument(8.1, 2.3, "AT")
    arrow(5.75, 3.3, 6.68, 3.3, style="-", ls="--")
    arrow(7.32, 3.3, 8.18, 3.3, style="-", ls="--")
    arrow(8.5, 2.98, 8.5, 0.75, ls="--", color=CRITICAL)
    ax.add_patch(plt.Polygon([[8.25, 0.75], [8.25, 0.25], [8.5, 0.5]], fc=SURFACE, ec=TEXT, lw=1.1))
    ax.add_patch(plt.Polygon([[8.75, 0.75], [8.75, 0.25], [8.5, 0.5]], fc=SURFACE, ec=TEXT, lw=1.1))
    ax.text(8.85, 0.85, "valve", fontsize=7.5, color=TEXT2)
    arrow(8.1, 1.98, 8.1, 1.62, style="-", ls="--")
    ax.text(5.0, 5.75, "PI loop: reactor temperature (TT) → controller (TC) → coolant valve",
            fontsize=8, color=CRITICAL, ha="left")
    ax.set_title("Jacketed CSTR with temperature control", loc="left")
    _save(fig, path)


def run_trends(run, path, title, sample_min=1.0, onset=None, truth=None):
    hours = np.arange(run.shape[0]) * sample_min / 60
    fig, axes = plt.subplots(4, 2, figsize=(10, 8), sharex=True)
    for i, (ax, v) in enumerate(zip(axes.ravel(), VARIABLES)):
        ax.plot(hours, run[:, i], color=SERIES[0], lw=0.9, label="measured")
        if truth is not None and v in truth:
            ax.plot(hours, truth[v], color=SERIES[1], lw=1.4, label="true value")
            ax.legend(loc="upper left")
        if onset is not None:
            ax.axvline(onset * sample_min / 60, color=TEXT2, ls=":", lw=1)
        ax.set_title(VARIABLE_LABELS[v], fontsize=9, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("time (h)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    _save(fig, path)


def monitoring_charts(monitor, runs, names, onset, path, sample_min=1.0):
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 2.3 * len(runs)), sharex=True)
    axes = np.atleast_2d(axes)
    for row, (run, name) in enumerate(zip(runs, names)):
        t2, spe = monitor.statistics(run)
        hours = np.arange(len(t2)) * sample_min / 60
        for col, (stat, lim, label) in enumerate([(t2, monitor.t2_limit_, "Hotelling T²"),
                                                   (spe, monitor.spe_limit_, "SPE (Q)")]):
            ax = axes[row, col]
            ax.semilogy(hours, stat, color=SERIES[0], lw=0.8)
            ax.axhline(lim, color=CRITICAL, ls="--", lw=1.2)
            ax.axvline(onset * sample_min / 60, color=TEXT2, ls=":", lw=1)
            ax.set_title(f"{name}: {label}", fontsize=9, loc="left")
            if row == 0 and col == 1:
                ax.text(0.99, 0.04, "dashed: 99% control limit   dotted: fault starts",
                        transform=ax.transAxes, ha="right", fontsize=7.5, color=TEXT2)
    for ax in axes[-1]:
        ax.set_xlabel("time (h)")
    fig.tight_layout()
    _save(fig, path)


def detection_summary(summary, path):
    """Grouped bars: detection rate per fault for each monitor (T2 or SPE)."""
    faults = summary["fault_label"].unique()
    monitors = summary["monitor"].unique()
    y = np.arange(len(faults))
    h = 0.8 / len(monitors)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for j, m in enumerate(monitors):
        d = summary[summary["monitor"] == m].set_index("fault_label").loc[faults]
        axes[0].barh(y + (j - (len(monitors) - 1) / 2) * h, d["fdr_pct"], height=h * 0.92,
                     color=SERIES[j], label=m)
        yy = y + (j - (len(monitors) - 1) / 2) * h
        axes[1].barh(yy, d["median_delay_min"], height=h * 0.92, color=SERIES[j], label=m)
        for yv, v in zip(yy, d["median_delay_min"]):
            axes[1].text(v + 4, yv, f"{v:.0f}", va="center", fontsize=7.5, color=TEXT2)
    axes[0].set_yticks(y, faults)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("fault detection rate after onset (%)")
    axes[0].set_xlim(0, 100)
    axes[1].set_xlabel("median detection delay (min)")
    axes[0].set_title("How much of the fault period is flagged", loc="left")
    axes[1].set_title("How quickly the fault is caught", loc="left")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def contribution_plots(contribs: dict, path):
    """Bar charts of each variable's share of the SPE after a fault is detected."""
    n = len(contribs)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.6), sharey=True)
    for ax, (name, c) in zip(np.atleast_1d(axes), contribs.items()):
        share = 100 * c / c.sum()
        colors = [SERIES[1] if s == share.max() else "#9ec5f4" for s in share]
        ax.barh(VARIABLES, share, color=colors)
        ax.set_title(name, fontsize=9, loc="left")
        ax.set_xlabel("share of SPE (%)")
    np.atleast_1d(axes)[0].invert_yaxis()
    fig.suptitle("Contribution plots point to the faulty variable", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout()
    _save(fig, path)


def confusion(cm, labels, path):
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 7))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else TEXT)
    ax.set_xlabel("predicted fault")
    ax.set_ylabel("true fault")
    ax.set_title("Diagnosis on unseen runs after an alarm (% of windows, grouped 6-fold CV)", loc="left", fontsize=10)
    fig.tight_layout()
    _save(fig, path)
