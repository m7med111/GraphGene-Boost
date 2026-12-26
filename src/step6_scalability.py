"""Stage 6: scalability.

  (a) training time / F1 / peak memory vs. fraction of training rows
      for GraphGene-Boost (final LightGBM stage), XGBoost, Random Forest,
      Logistic Regression                                 -> scal_rows.csv/.png
  (b) cost of one GraphSAGE (DGI) epoch vs. graph size (time steps 1..k)
                                                          -> scal_graph.csv/.png
"""
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import DeepGraphInfomax
from xgboost import XGBClassifier

import config as C
import data
from features import build, load_graph_features
from graph_models import SAGEEncoder, _corrupt, _summary, to_torch
from utils import measure

warnings.filterwarnings("ignore")


def rows_scaling(d):
    emb, score = load_graph_features()
    full, _, _ = build(d, emb, score)
    raw, _, _ = build(d, use_emb=False, use_score=False)
    X_h = full[:, np.load(C.ARTIFACT_DIR / "ga_mask_full.npy")]
    models = {
        "GraphGene-Boost": (lambda: LGBMClassifier(**C.LGBM_PARAMS, random_state=0, n_jobs=C.N_JOBS), X_h),
        "XGBoost": (lambda: XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                                          subsample=0.8, colsample_bytree=0.8, n_jobs=C.N_JOBS,
                                          random_state=0, verbosity=0), raw),
        "Random Forest": (lambda: RandomForestClassifier(n_estimators=300, max_features=50,
                                                         n_jobs=C.N_JOBS, random_state=0), raw),
        "Logistic Regression": (lambda: make_pipeline(StandardScaler(),
                                                      LogisticRegression(max_iter=2000)), raw),
    }
    tr = np.where(d.train)[0]
    rng = np.random.default_rng(C.SEED)
    rows = []
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        idx = np.sort(rng.choice(tr, int(frac * len(tr)), replace=False))
        for name, (make, X) in models.items():
            m = make()
            with measure() as cost:
                m.fit(X[idx], d.y[idx])
            f1 = f1_score(d.y[d.test], m.predict_proba(X[d.test])[:, 1] >= C.THRESHOLD)
            rows.append(dict(model=name, fraction=frac, n_rows=len(idx), f1=f1,
                             train_time_s=cost["time_s"], peak_mem_mb=cost["mem_mb"]))
            print(f"  {frac:.2f} {name:20s} F1 {f1:.4f}  {cost['time_s']:.2f}s")
    df = pd.DataFrame(rows); df.to_csv(C.TABLE_DIR / "scal_rows.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, g in df.groupby("model", sort=False):
        ax[0].plot(g.n_rows, g.train_time_s, marker="o", label=name)
        ax[1].plot(g.n_rows, g.f1, marker="o", label=name)
    ax[0].set_xlabel("Training rows"); ax[0].set_ylabel("Training time (s)")
    ax[1].set_xlabel("Training rows"); ax[1].set_ylabel("Test F1")
    for a in ax: a.grid(alpha=.3)
    ax[1].legend(fontsize=8); fig.tight_layout()
    fig.savefig(C.FIG_DIR / "scal_rows.png", dpi=200); plt.close(fig)


def graph_scaling(d):
    """One DGI epoch = one update per time-step graph, over steps 1..k."""
    g = to_torch(d)
    rows = []
    for k in (5, 10, 20, 34, 49):
        steps = [t for t in g.graphs if t <= k]
        model = DeepGraphInfomax(C.EMB_DIM, SAGEEncoder(g.in_dim), _summary, _corrupt)
        opt = torch.optim.Adam(model.parameters(), lr=C.DGI_LR)
        times = []
        with measure() as cost:
            for _ in range(3):
                t0 = time.perf_counter()
                for t in steps:
                    _, xs, es = g.graphs[t]
                    opt.zero_grad(); pos, neg, s = model(xs, es)
                    model.loss(pos, neg, s).backward(); opt.step()
                times.append(time.perf_counter() - t0)
        rows.append(dict(max_step=k, nodes=int(sum(len(g.graphs[t][0]) for t in steps)),
                         edges=int(sum(g.graphs[t][2].size(1) for t in steps) // 2),
                         epoch_time_s=float(np.median(times)), peak_mem_mb=cost["mem_mb"]))
        print("  ", rows[-1])
    df = pd.DataFrame(rows); df.to_csv(C.TABLE_DIR / "scal_graph.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(df.nodes, df.epoch_time_s, "o-")
    ax.set_xlabel("Nodes in graph"); ax.set_ylabel("DGI epoch time (s)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "scal_graph.png", dpi=200); plt.close(fig)


def main():
    d = data.load()
    print("(a) rows"); rows_scaling(d)
    print("(b) graph size"); graph_scaling(d)


if __name__ == "__main__":
    main()
