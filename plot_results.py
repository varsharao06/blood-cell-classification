"""Plot only the original Colab history and results from the original checkpoint."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def plot(rows, report, path=None):
    if report["outputs"] != 18:
        raise ValueError("Use the reference run with the original Colab training history.")
    ink, green, blue, terracotta = "#202e49", "#067564", "#5152ad", "#ad4535"
    labels = [x.upper() if x == "ig" else x.capitalize() for x in report["labels"]]
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "svg.hashsalt": "pbc", "svg.fonttype": "none"}):
        fig = plt.figure(figsize=(13, 6))
        ax = fig.add_axes([.055, .55, .33, .255])
        loss = fig.add_axes([.055, .125, .33, .255])
        mat = fig.add_axes([.54, .16, .445, .655])
        fig.text(.03, .93, "Original training run", fontsize=17, weight="bold")
        fig.text(.49, .93, "Test predictions", fontsize=17, weight="bold")
        fig.text(.49, .867, "Rows show folder labels. Columns show predicted cell types.", fontsize=11)
        epochs = np.arange(1, len(rows)+1)
        for axis, key, title in [(ax, "accuracy", "Accuracy"), (loss, "loss", "Cross-entropy loss")]:
            for prefix, name, color in [("", "Training", blue), ("val_", "Validation", green)]:
                axis.plot(epochs, [row[prefix+key] for row in rows], "o-", markersize=4,
                          lw=2.2, color=color, label=name)
            axis.set_xticks(epochs)
            axis.set_title(title, loc="left", fontsize=11, pad=8, weight="bold")
            axis.spines[:].set_visible(False)
            axis.grid(axis="y", color="#dbe3eb")
            axis.set_axisbelow(True)
            axis.tick_params(length=0, pad=5)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(loc="lower right", fontsize=9, frameon=False, ncol=2)
        loss.set_xlabel("Epoch", labelpad=8)
        counts = np.array(report["test"]["matrix"])
        if not counts[:, -1].sum():
            counts = counts[:, :-1]
        rates = counts/counts.sum(axis=1, keepdims=True)
        mat.imshow(rates, aspect="auto", vmin=0, vmax=1,
                   cmap=LinearSegmentedColormap.from_list("score", ["#f3f6fa", "#95ccbe", "#065b5b"]))
        mat.set_xticks(range(counts.shape[1]), (labels+["Other"])[:counts.shape[1]],
                       rotation=34, ha="right", fontsize=10)
        mat.set_yticks(range(8), labels, fontsize=10)
        mat.tick_params(length=0, pad=7)
        mat.spines[:].set_visible(False)
        for (i, j), x in np.ndenumerate(counts):
            mat.text(j, i, str(x) if x else "·", ha="center", va="center", fontsize=11,
                     color="white" if rates[i,j]>.62 else (terracotta if x>=10 else ink),
                     weight="bold" if i==j or x>=10 else "normal")
        if path:
            fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
        return fig


if __name__ == "__main__":
    plot(json.loads(Path("colab_history.json").read_text()),
         json.loads(Path("metrics.json").read_text()), "performance.svg")
