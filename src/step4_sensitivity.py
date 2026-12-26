"""Stage 4: sensitivity / robustness analysis of GraphGene-Boost.

  (a) decision threshold                     -> sens_threshold.png
  (b) LightGBM num_leaves x learning_rate    -> sens_lgbm_grid.csv / .png
  (c) GA parsimony penalty lambda            -> sens_ga_lambda.csv / .png
  (d) DGI embedding dimension                -> sens_emb_dim.csv / .png
  (e) Gaussian noise on test features        -> sens_noise.csv / .png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from xgboost import XGBClassifier

import config as C
import data
from features import build, load_graph_features
from ga import GeneticSelector
from graph_models import to_torch, train_dgi
from utils import set_seed

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2]


def f1_of(params, X, d, seed):
    m = LGBMClassifier(**{**C.LGBM_PARAMS, **params}, random_state=seed, n_jobs=C.N_JOBS)
    m.fit(X[d.train], d.y[d.train])
    return f1_score(d.y[d.test], m.predict_proba(X[d.test])[:, 1] >= C.THRESHOLD)


def threshold_curve(d):
    prob = np.load(C.ARTIFACT_DIR / "test_prob_hybrid_seed0.npy")
    yt = d.y[d.test]
    ts = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = [dict(threshold=t, precision=precision_score(yt, prob >= t, zero_division=0),
                 recall=recall_score(yt, prob >= t), f1=f1_score(yt, prob >= t)) for t in ts]
    df = pd.DataFrame(rows); df.to_csv(C.TABLE_DIR / "sens_threshold.csv", index=False)
    plt.figure(figsize=(5, 3.4))
    for c in ("precision", "recall", "f1"):
        plt.plot(df.threshold, df[c], marker="o", ms=3, label=c.capitalize())
    plt.xlabel("Decision threshold"); plt.ylabel("Score"); plt.ylim(0, 1)
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(C.FIG_DIR / "sens_threshold.png", dpi=200); plt.close()


def lgbm_grid(d, X):
    rows = []
    for nl in (15, 31, 63, 127):
        for lr in (0.01, 0.05, 0.1, 0.2):
            f = [f1_of(dict(num_leaves=nl, learning_rate=lr), X, d, s) for s in SEEDS]
            rows.append(dict(num_leaves=nl, learning_rate=lr, f1_mean=np.mean(f), f1_std=np.std(f)))
            print(f"  leaves {nl:3d} lr {lr:.2f}  F1 {np.mean(f):.4f}")
    df = pd.DataFrame(rows); df.to_csv(C.TABLE_DIR / "sens_lgbm_grid.csv", index=False)
    piv = df.pivot(index="num_leaves", columns="learning_rate", values="f1_mean")
    plt.figure(figsize=(4.6, 3.6))
    plt.imshow(piv.values, cmap="viridis", aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            plt.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", color="w", fontsize=8)
    plt.xticks(range(piv.shape[1]), piv.columns); plt.yticks(range(piv.shape[0]), piv.index)
    plt.xlabel("learning rate"); plt.ylabel("num_leaves"); plt.colorbar(label="Test F1")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "sens_lgbm_grid.png", dpi=200); plt.close()


def ga_lambda(d, full):
    rows = []
    for lam in (0.0, 0.02, 0.05, 0.1):
        ga = GeneticSelector(lam=lam, generations=5, seed=C.SEED, verbose=False)
        ga.fit(full[d.inner_train], d.y[d.inner_train], full[d.inner_val], d.y[d.inner_val],
               seed_masks=[np.ones(full.shape[1], bool)])
        X = full[:, ga.best_mask_]
        f = [f1_of({}, X, d, s) for s in SEEDS]
        rows.append(dict(lam=lam, n_features=int(ga.best_mask_.sum()),
                         f1_mean=np.mean(f), f1_std=np.std(f)))
        print(f"  lambda {lam:.2f}  #feat {ga.best_mask_.sum():3d}  F1 {np.mean(f):.4f}")
    df = pd.DataFrame(rows); df.to_csv(C.TABLE_DIR / "sens_ga_lambda.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.errorbar(df.lam, df.f1_mean, df.f1_std, marker="o", capsize=3, label="Test F1")
    ax.set_xlabel("GA parsimony penalty λ"); ax.set_ylabel("Test F1")
    ax2 = ax.twinx(); ax2.plot(df.lam, df.n_features, "s--", color="tab:orange")
    ax2.set_ylabel("# selected features", color="tab:orange")
    ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(C.FIG_DIR / "sens_ga_lambda.png", dpi=200); plt.close(fig)


def emb_dim(d, score):
    g = to_torch(d)
    rows = []
    for dim in (16, 32, 64, 128):
        emb = train_dgi(g, emb_dim=dim, verbose=False)
        X, _, _ = build(d, emb, score)
        f = [f1_of({}, X, d, s) for s in SEEDS]
        rows.append(dict(emb_dim=dim, f1_mean=np.mean(f), f1_std=np.std(f)))
        print(f"  emb dim {dim:3d}  F1 {np.mean(f):.4f}")
    df = pd.DataFrame(rows); df.to_csv(C.TABLE_DIR / "sens_emb_dim.csv", index=False)
    plt.figure(figsize=(5, 3.4))
    plt.errorbar(df.emb_dim, df.f1_mean, df.f1_std, marker="o", capsize=3)
    plt.xscale("log", base=2); plt.xticks(df.emb_dim, df.emb_dim)
    plt.xlabel("DGI embedding dimension"); plt.ylabel("Test F1 (no GA)"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "sens_emb_dim.png", dpi=200); plt.close()


def noise(d, X_h, X_raw):
    rng = np.random.default_rng(C.SEED)
    h = LGBMClassifier(**C.LGBM_PARAMS, random_state=0, n_jobs=C.N_JOBS).fit(X_h[d.train], d.y[d.train])
    x = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
                      colsample_bytree=0.8, n_jobs=C.N_JOBS, random_state=0, verbosity=0
                      ).fit(X_raw[d.train], d.y[d.train])
    rows = []
    for sigma in (0.0, 0.05, 0.1, 0.25, 0.5):
        r = dict(sigma=sigma)
        for name, model, X in (("GraphGene-Boost", h, X_h), ("XGBoost", x, X_raw)):
            Xt = X[d.test]
            Xn = Xt + rng.normal(0, 1, Xt.shape) * sigma * X[d.train].std(0)
            r[name] = f1_score(d.y[d.test], model.predict_proba(Xn)[:, 1] >= C.THRESHOLD)
        rows.append(r); print("  noise", r)
    df = pd.DataFrame(rows); df.to_csv(C.TABLE_DIR / "sens_noise.csv", index=False)
    plt.figure(figsize=(5, 3.4))
    for c in ("GraphGene-Boost", "XGBoost"):
        plt.plot(df.sigma, df[c], marker="o", label=c)
    plt.xlabel("Gaussian noise σ (× feature std)"); plt.ylabel("Test F1")
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(C.FIG_DIR / "sens_noise.png", dpi=200); plt.close()


def main():
    set_seed(C.SEED)
    d = data.load()
    emb, score = load_graph_features()
    full, _, _ = build(d, emb, score)
    raw, _, _ = build(d, use_emb=False, use_score=False)
    X_h = full[:, np.load(C.ARTIFACT_DIR / "ga_mask_full.npy")]
    print("(a) threshold"); threshold_curve(d)
    print("(b) LightGBM grid"); lgbm_grid(d, X_h)
    print("(c) GA lambda"); ga_lambda(d, full)
    print("(d) embedding dim"); emb_dim(d, score)
    print("(e) noise"); noise(d, X_h, raw)


if __name__ == "__main__":
    main()
