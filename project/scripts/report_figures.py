"""Static figures for Markdown reports, rendered without a display."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

BLUE, ORANGE, TEAL = "#1D4ED8", "#B45309", "#087F75"


class Figures:
    def __init__(self, output, split):
        self.output = output / "figures" / split
        self.output.mkdir(parents=True, exist_ok=True)
        self.links = []

    def save(self, fig, name, description):
        path = self.output / (name + ".png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.links.append(f"![{description}]({path.relative_to(self.output.parent.parent).as_posix()})")

    @staticmethod
    def style(ax, title, xlabel="", ylabel=""):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18, axis="y")
        ax.set_axisbelow(True)

    def timeline(self, name, title, series, xlabel="Epoch"):
        fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
        colors = plt.get_cmap("tab10").colors if len(series) > 3 else (BLUE, ORANGE, TEAL)
        for index, (label, values) in enumerate(series.items()):
            xs, ys = zip(*values) if values else ([], [])
            ax.plot(xs, ys, label=label, color=colors[index % len(colors)],
                    linestyle=("-", "--", ":")[index % 3],
                    marker=("o", "s", "^", "D")[index % 4] if 0 < len(xs) <= 60 else None,
                    markersize=3, linewidth=1.8)
        self.style(ax, title, xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(series) > 1:
            ax.legend(frameon=False, loc="best", ncols=2 if len(series) > 5 else 1)
        self.save(fig, name, title)

    def bars(self, name, title, rows, bounded=True):
        rows = [(label, value) for label, value in rows if value is not None]
        if not rows:
            return
        fig, ax = plt.subplots(figsize=(8, max(2.6, .32 * len(rows) + 1.4)), layout="constrained")
        labels, values = zip(*rows)
        bars = ax.barh(list(labels), values, color=BLUE, alpha=.88)
        ax.bar_label(bars, fmt="%.3f" if bounded else "%g", padding=4, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.13 if bounded else max(1, max(values) * 1.18))
        self.style(ax, title)
        self.save(fig, name, title)

    def curves(self, name, title, curves):
        if not curves:
            return
        fig, axes = plt.subplots(1, len(curves), figsize=(4.6 * len(curves), 3.6), squeeze=False,
                                 layout="constrained")
        for ax, (kind, (x, y)) in zip(axes[0], curves.items(), strict=True):
            ax.plot(x, y, color=TEAL, linewidth=2)
            if kind == "ROC":
                ax.plot([0, 1], [0, 1], "--", color="#737373", linewidth=1)
            axes_labels = {"ROC": ("False positive rate", "Recall"),
                           "Precision–Recall": ("Recall", "Precision"),
                           "Confidence–F1": ("Confidence", "F1"),
                           "PRO": ("False positive rate", "Region overlap")}
            self.style(ax, kind, *axes_labels[kind])
            ax.set(xlim=(0, .30 if kind == "PRO" else 1), ylim=(0, 1.02))
        fig.suptitle(title)
        self.save(fig, name, title)

    def matrix(self, name, title, matrix, labels):
        size = 10 if len(labels) > 10 else 4.8
        fig, ax = plt.subplots(figsize=(size, size * .84), layout="constrained")
        sums = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, sums, out=np.zeros(matrix.shape), where=sums != 0)
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
               xlabel="Prediction", ylabel="Ground truth", title=title)
        ax.tick_params(axis="x", labelrotation=90 if len(labels) > 2 else 0, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        if len(labels) <= 4:
            for (i, j), count in np.ndenumerate(matrix):
                ax.text(j, i, str(count), ha="center", va="center",
                        color="white" if normalized[i, j] > .5 else "black")
        fig.colorbar(image, ax=ax, label="Fraction within ground-truth row", shrink=.82)
        self.save(fig, name, title)

    def histogram(self, name, title, values, xlabel):
        if not len(values):
            return
        fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
        ax.hist(values, bins=20, range=(.5, 1), color=TEAL, edgecolor="white")
        self.style(ax, title, xlabel, "Boxes")
        self.save(fig, name, title)
