"""Figures. Colour-blind-safe, and one message per figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import read_image
from .metrics import flexible_calibration, net_benefit

COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _finish(figure, path, synthetic):
    if synthetic:
        box = figure.get_tightbbox()  # inches; place the label below everything else
        figure.text(
            0.5,
            (box.y0 - 0.12) / figure.get_figheight(),
            "Generated test images: software check, not a result",
            ha="center",
            va="top",
            color="#B00020",
            fontsize=9,
        )
    figure.savefig(path)
    plt.close(figure)


def _calibration_band(y, p, clusters, grid, n_boot, seed):
    names, index = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        weights = counts[index].astype(float)
        if len(np.unique(y[weights > 0])) == 2:
            curves.append(flexible_calibration(y, p, weights, grid))
    return np.nanquantile(np.array(curves), [0.025, 0.975], axis=0)


def calibration(groups, path, synthetic, n_boot=200, seed=0):
    """groups: {title: (y, p, clusters)}"""
    figure, axes = plt.subplots(
        2,
        len(groups),
        figsize=(3.5 * len(groups), 4.4),
        sharex=True,
        squeeze=False,
        gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08},
    )
    for column, (title, (y, p, clusters)) in enumerate(groups.items()):
        top, bottom = axes[0, column], axes[1, column]
        colour = COLOURS[column % len(COLOURS)]
        grid = np.linspace(*np.quantile(p, [0.01, 0.99]), 100)
        low, high = _calibration_band(y, p, clusters, grid, n_boot, seed)
        top.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Ideal")
        top.fill_between(grid, low, high, color=colour, alpha=0.2, lw=0, label="95% band")
        top.plot(grid, flexible_calibration(y, p, grid=grid), color=colour, lw=2, label="Model")
        top.set(title=title, ylim=(0, 1), xlim=(0, 1))
        bins = np.linspace(0, 1, 31)
        bottom.hist(
            [p[y == 0], p[y == 1]],
            bins=bins,
            stacked=True,
            color=["#BBBBBB", "#444444"],
            label=["Normal", "Tumour"],
        )
        bottom.set(xlabel="Predicted probability", yticks=[])
        if column == 0:
            top.set_ylabel("Observed proportion")
            top.legend(frameon=False, fontsize=8, loc="upper left")
            bottom.legend(frameon=False, fontsize=7, loc="upper center")
            bottom.set_ylabel("Count")
    _finish(figure, path, synthetic)


def forest(table, criteria, path, synthetic):
    """table: columns group, metric, estimate, lower, upper."""
    labels = {"auc": "AUC", "cal_slope": "Calibration slope", "oe_ratio": "Observed / expected"}
    ideal = {"auc": None, "cal_slope": 1, "oe_ratio": 1}
    groups = list(dict.fromkeys(table["group"]))
    figure, axes = plt.subplots(1, 3, figsize=(10, 0.55 * len(groups) + 1.4), sharey=True)
    for axis, metric in zip(axes, labels):
        part = table[table.metric == metric].set_index("group").loc[groups]
        position = np.arange(len(groups))[::-1]
        if metric in criteria:
            low, high = criteria[metric]
            axis.axvspan(low, high, color="#009E73", alpha=0.12, lw=0)
        if ideal[metric]:
            axis.axvline(ideal[metric], color="grey", ls="--", lw=1)
        axis.hlines(position, part.lower, part.upper, color="#333333", lw=1.8)
        axis.plot(part.estimate, position, "o", color="#0072B2", ms=7)
        axis.set(title=labels[metric], yticks=position, ylim=(-0.6, len(groups) - 0.4))
        axis.set_yticklabels(groups)
    axes[1].set_xlabel("Point: estimate. Line: 95% patient-level interval. Green: acceptance range")
    _finish(figure, path, synthetic)


def updating(summary, path, synthetic):
    """summary: output of summarise_updates plus a 'group' column."""
    groups = list(dict.fromkeys(summary["group"]))
    figure, axes = plt.subplots(
        1, len(groups), figsize=(4.4 * len(groups), 3.4), sharey=True, squeeze=False
    )
    for axis, group in zip(axes[0], groups):
        part = summary[summary.group == group]
        for colour, method in zip(
            ["#777777", *COLOURS], ["none", "intercept", "logistic", "isotonic"]
        ):
            line = part[part.method == method]
            axis.plot(
                line.n_patients,
                line.brier_median,
                "o-",
                color=colour,
                lw=1.8,
                label="original model" if method == "none" else method,
            )
        axis.set(
            title=group,
            xlabel="Local patients used for updating",
            xticks=sorted(part.n_patients.unique()),
        )
    axes[0, 0].set_ylabel("Median Brier score\n(remaining patients, lower is better)")
    axes[0, -1].legend(frameon=False, fontsize=8)
    _finish(figure, path, synthetic)


def decision_curve(groups, prevalence, path, synthetic):
    """groups: {title: (y, p, weights)}, all referring to the same prevalence."""
    thresholds = np.linspace(0.01, 0.5, 60)
    figure, axes = plt.subplots(
        1, len(groups), figsize=(4.4 * len(groups), 3.4), sharey=True, squeeze=False
    )
    for axis, (title, (y, p, w)) in zip(axes[0], groups.items()):
        model = [net_benefit(y, p, t, w) for t in thresholds]
        everyone = [net_benefit(y, np.ones_like(p), t, w) for t in thresholds]
        axis.plot(thresholds, model, color="#0072B2", lw=2, label="Model")
        axis.plot(thresholds, everyone, color="#D55E00", lw=1.3, label="Flag all")
        axis.axhline(0, color="grey", lw=1.3, label="Flag none")
        axis.set(title=title, xlabel="Risk threshold", ylim=(-0.25 * prevalence, 1.1 * prevalence))
    axes[0, 0].set_ylabel(f"Net benefit at {prevalence:.0%} prevalence")
    axes[0, -1].legend(frameon=False, fontsize=8)
    _finish(figure, path, synthetic)


def shift(table, path, synthetic, top=10):
    chosen = table.loc[table.abs().max(axis=1).sort_values(ascending=False).index[:top]]
    figure, axis = plt.subplots(figsize=(2.2 + 1.3 * table.shape[1], 0.34 * len(chosen) + 1.2))
    limit = max(1.0, float(np.nanmax(np.abs(chosen.to_numpy()))))
    image = axis.imshow(chosen, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for i, row in enumerate(chosen.to_numpy()):
        for j, value in enumerate(row):
            axis.text(
                j,
                i,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.6 * limit else "black",
            )
    axis.set_xticks(range(table.shape[1]), [f"Hospital {c}" for c in table.columns])
    axis.set_yticks(range(len(chosen)), [n.replace("_", " ") for n in chosen.index])
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    figure.colorbar(image, label="Difference from development (SD)")
    _finish(figure, path, synthetic)


def montage(errors, prob, path, synthetic):
    if errors.empty:
        return
    columns = min(6, len(errors))
    rows = int(np.ceil(len(errors) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(1.8 * columns, 2.2 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, row in zip(axes.flat, errors.itertuples()):
        axis.imshow(read_image(row.path))
        truth = "tumour" if row.tumor else "normal"
        axis.set_title(f"Hospital {row.center}: {truth}\np = {getattr(row, prob):.2f}", fontsize=8)
    _finish(figure, path, synthetic)
