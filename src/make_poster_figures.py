"""Poster-style figures (large fonts, one palette) built from results/tables.

Run:  python src/make_poster_figures.py   ->  poster/figures/*.png
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = ROOT / "poster" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY, OURS, GREY, LIGHT, TEAL = "#0B2545", "#F28C28", "#9AA5B1", "#D9DEE4", "#13807A"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 22, "axes.titlesize": 26,
    "axes.labelsize": 22, "axes.edgecolor": NAVY, "axes.labelcolor": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY, "text.color": NAVY,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
})


def mean(s):
    return float(str(s).split("±")[0])


def r3(v):
    """Round half up to 3 decimals (0.8125 -> 0.813, as in the report)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(v)).quantize(Decimal("0.001"), ROUND_HALF_UP))


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Main results: F1 and PR-AUC per model -------------------------------------
m = pd.read_csv(T / "main_results.csv")
m["f1m"], m["prm"] = m.f1.map(mean), m.pr_auc.map(mean)
m["label"] = m.model.replace({"GraphGene-Boost (proposed)": "GraphGene-Boost (ours)",
                              "GraphSAGE (end-to-end)": "GraphSAGE alone"})
m = m.sort_values("f1m")
fig, ax = plt.subplots(figsize=(12, 7.5))
y = range(len(m))
ours = m.label.str.contains("ours")
ax.barh([i + 0.2 for i in y], m.f1m, 0.38, color=[OURS if o else NAVY for o in ours], label="F1 (catch + accuracy balance)")
ax.barh([i - 0.2 for i in y], m.prm, 0.38, color=[OURS if o else GREY for o in ours], alpha=0.55, label="PR-AUC (ranking quality)")
for i, (f, p) in enumerate(zip(m.f1m, m.prm)):
    ax.text(f + 0.01, i + 0.2, r3(f), va="center", fontsize=18)
    ax.text(p + 0.01, i - 0.2, r3(p), va="center", fontsize=18, color="#555")
ax.set_yticks(list(y), m.label, fontsize=20)
for t, o in zip(ax.get_yticklabels(), ours):
    if o:
        t.set_fontweight("bold"); t.set_color(OURS)
ax.set_xlim(0, 1.08)
ax.set_xlabel("Score on test data (higher is better)")
ax.legend(loc="lower right", fontsize=17, frameon=False)
save(fig, "p_main_results.png")

# 2. GA evolution ---------------------------------------------------------------
g = pd.read_csv(T / "ga_history_full.csv")
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.plot(g.generation, g.best_f1, "-o", color=OURS, lw=4, ms=10, label="Best individual: F1")
ax.plot(g.generation, g.mean_fitness, "--", color=GREY, lw=3, label="Population average fitness")
ax.set_xlabel("Generation")
ax.set_ylabel("Validation score")
ax.set_ylim(0.925, 0.975)
ax2 = ax.twinx()
ax2.step(g.generation, g.n_features, where="mid", color=TEAL, lw=3, label="Features kept by best")
ax2.set_ylabel("Features kept", color=TEAL)
ax2.tick_params(axis="y", colors=TEAL)
ax2.set_ylim(90, 135)
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(TEAL)
ax2.spines["top"].set_visible(False)
ax.text(0.3, 0.9578, f"{g.best_f1.iloc[0]:.3f}", ha="left", va="top", fontsize=18, color=OURS, fontweight="bold")
ax.text(15, g.best_f1.iloc[-1] + 0.0015, f"{g.best_f1.iloc[-1]:.3f}", ha="center", fontsize=18, color=OURS, fontweight="bold")
ax2.text(0.65, 115, f"{g.n_features.iloc[0]} features", va="top", fontsize=18, color=TEAL, fontweight="bold")
ax2.text(15, g.n_features.iloc[-1] - 3.5, f"{g.n_features.iloc[-1]} features", ha="right", fontsize=18, color=TEAL, fontweight="bold")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=16, frameon=False)
save(fig, "p_ga_evolution.png")

# 3. Ablation ---------------------------------------------------------------------
a = pd.read_csv(T / "ablation.csv")
a["f1m"], a["prm"] = a.f1.map(mean), a.pr_auc.map(mean)
a["label"] = a.model.replace({"GraphGene-Boost (proposed)": "All pieces (ours)",
                              "LightGBM + emb + score (no GA)": "+ emb + score, no GA",
                              "LightGBM + GA (raw only)": "GA on raw only",
                              "LightGBM + embeddings": "+ embeddings",
                              "LightGBM + risk score": "+ risk score",
                              "LightGBM (raw)": "LightGBM raw (start)"})
fig, ax = plt.subplots(figsize=(12, 6.5))
cols = [OURS if "ours" in l else (TEAL if "embeddings" == l.strip("+ ") else NAVY) for l in a.label]
ax.bar(a.label, a.f1m, color=cols)
for i, (f, n) in enumerate(zip(a.f1m, a.n_features)):
    ax.text(i, f + 0.0008, f"{r3(f)}\n{int(n)} feat.", ha="center", fontsize=16)
ax.set_ylim(0.80, 0.83)
ax.set_ylabel("F1 on test data")
plt.setp(ax.get_xticklabels(), rotation=22, ha="right", fontsize=17)
ax.text(0.01, 0.97, "y-axis zoomed: 0.80 to 0.83", transform=ax.transAxes, fontsize=14, color="#777", va="top")
save(fig, "p_ablation.png")

# 4. SHAP groups donut ----------------------------------------------------------------
s = pd.read_csv(T / "shap_groups.csv")
names = {"local": "Local\n(original)", "aggregated": "Aggregated\n(original)",
         "embedding": "Graph\nembeddings", "risk_score": "Graph\nrisk score"}
fig, ax = plt.subplots(figsize=(8, 8))
w, _ = ax.pie(s["share_%"], colors=[NAVY, GREY, TEAL, OURS], startangle=90,
              wedgeprops=dict(width=0.42, edgecolor="white", linewidth=3))
for wedge, (_, r) in zip(w, s.iterrows()):
    import numpy as np
    ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
    ax.text(1.32 * np.cos(ang), 1.32 * np.sin(ang), f"{names[r.group]}\n{r['share_%']:.0f}%",
            ha="center", va="center", fontsize=20)
ax.text(0, 0, "26%\nfrom the\ngraph", ha="center", va="center", fontsize=26, fontweight="bold", color=TEAL)
save(fig, "p_shap_groups.png")

# 5. Threshold sensitivity --------------------------------------------------------------
th = pd.read_csv(T / "sens_threshold.csv")
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.plot(th.threshold, th.precision, color=NAVY, lw=4, label="Precision")
ax.plot(th.threshold, th.recall, color=TEAL, lw=4, label="Recall")
ax.plot(th.threshold, th.f1, color=OURS, lw=5, label="F1")
ax.axvline(0.5, color=GREY, ls="--", lw=2)
ax.text(0.51, 0.865, "default 0.5", color="#666", fontsize=17)
ax.set_xlabel("Decision threshold (probability needed to flag)")
ax.set_ylim(0.65, 1.0)
ax.legend(fontsize=18, frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.3), ncol=3)
save(fig, "p_threshold.png")

# 6. Scalability (rows) ---------------------------------------------------------------
sc = pd.read_csv(T / "scal_rows.csv")
fig, ax = plt.subplots(figsize=(12, 6.5))
for name, c, lw, dy in [("Random Forest", GREY, 3, 0), ("XGBoost", NAVY, 3, 6), ("GraphGene-Boost", OURS, 5, -7)]:
    d = sc[sc.model == name]
    ax.plot(d.n_rows / 1000, d.train_time_s, "-o", color=c, lw=lw, ms=9, label=name)
    ax.text(d.n_rows.iloc[-1] / 1000 + 0.6, d.train_time_s.iloc[-1] + dy, f"{d.train_time_s.iloc[-1]:.0f} s",
            va="center", fontsize=18, color=c)
ax.set_xlabel("Training rows (thousands)")
ax.set_ylabel("Training time (s)")
ax.set_xlim(0, 34)
ax.legend(fontsize=18, frameon=False)
save(fig, "p_scalability.png")

# 7. Embedding-size + LightGBM-grid sensitivity (small) -------------------------------
e = pd.read_csv(T / "sens_emb_dim.csv")
fig, ax = plt.subplots(figsize=(8, 6))
ax.errorbar(e.emb_dim.astype(str), e.f1_mean, yerr=e.f1_std, fmt="-o", color=OURS, lw=4, ms=12, capsize=8)
ax.set_ylim(0.79, 0.83)
ax.set_xlabel("Embedding size")
ax.set_ylabel("F1")
save(fig, "p_emb_dim.png")

print("figures written to", OUT)
