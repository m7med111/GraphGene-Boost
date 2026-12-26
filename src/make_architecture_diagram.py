"""Draws the GraphGene-Boost architecture diagram -> results/figures/architecture.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config as C

COL = {"data": "#dbe9f6", "graph": "#d8efd3", "ga": "#fde4c8", "clf": "#e8dcf3", "out": "#f6d5d5"}


def box(ax, x, y, w, h, text, kind, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=COL[kind], ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2, text=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 lw=1.2, color="#333"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=7, style="italic")


def main():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")

    box(ax, 0.1, 2.1, 1.9, 1.3, "Elliptic transaction graph\n203k nodes, 234k edges\n165 features / node\n49 time steps", "data")

    # graph branch
    box(ax, 2.6, 3.7, 2.5, 1.2, "Deep Graph Infomax\n2-layer GraphSAGE encoder\n(self-supervised, no labels)", "graph")
    box(ax, 2.6, 2.15, 2.5, 1.2, "Out-of-fold supervised\nGraphSAGE (5 folds over\ntime steps)", "graph")
    box(ax, 2.6, 0.5, 2.5, 1.2, "Raw node features\n93 local + 72 aggregated", "data")
    box(ax, 5.6, 3.85, 1.9, 0.9, "64-d structural\nembeddings", "graph")
    box(ax, 5.6, 2.3, 1.9, 0.9, "graph risk score\nP(illicit | neighbourhood)", "graph")
    box(ax, 5.6, 0.65, 1.9, 0.9, "165 raw features", "data")
    for y_from, y_to in ((4.3, 4.3), (2.75, 2.75), (1.1, 1.1)):
        arrow(ax, 5.1, y_from, 5.6, y_to)
    arrow(ax, 2.0, 2.9, 2.6, 4.2); arrow(ax, 2.0, 2.75, 2.6, 2.75); arrow(ax, 2.0, 2.6, 2.6, 1.1)

    # concat + GA
    box(ax, 8.0, 1.9, 1.5, 1.7, "Concatenate\n230 candidate\nfeatures\n\nGenetic\nAlgorithm\nfeature selection", "ga", fs=8)
    for y in (4.3, 2.75, 1.1):
        arrow(ax, 7.5, y, 8.0, 2.75)
    ax.text(8.75, 1.55, "fitness = F1(val steps 29–34)\n − λ·|selected|/230", ha="center",
            fontsize=7, style="italic")

    box(ax, 10.0, 2.25, 1.15, 1.0, "LightGBM\nclassifier", "clf")
    arrow(ax, 9.5, 2.75, 10.0, 2.75, "selected\nsubset")
    box(ax, 10.0, 0.6, 1.15, 1.0, "Illicit /\nlicit", "out")
    arrow(ax, 10.575, 2.25, 10.575, 1.6)
    box(ax, 10.0, 3.9, 1.9, 0.85, "SHAP explanations\n(per feature & group)", "out", fs=8)
    arrow(ax, 10.575, 3.25, 10.8, 3.9)

    ax.text(6, 5.05, "GraphGene-Boost: GraphSAGE representations + GA feature selection + gradient boosting",
            ha="center", fontsize=11, weight="bold")
    plt.savefig(C.FIG_DIR / "architecture.png", dpi=220, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
