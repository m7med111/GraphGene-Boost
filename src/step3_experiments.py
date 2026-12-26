"""Stage 3: baselines vs. GraphGene-Boost, ablation study, significance tests.

Every model is trained on time steps 1-34 and evaluated on 35-49, repeated for
N_SEEDS random seeds. Outputs (results/tables, results/figures):
  runs_all_seeds.csv        one row per (model, seed)
  main_results.csv          mean +- std per model (baselines + hybrid)
  ablation.csv              mean +- std per ablation variant
  significance.csv          Wilcoxon / McNemar / bootstrap CI vs. the hybrid
  per_step_f1.png           F1 per test time step (dark-market shutdown)
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import chi2
from xgboost import XGBClassifier

import config as C
import data
from features import build, load_graph_features
from graph_models import to_torch, train_sage
from utils import measure, metrics, set_seed

warnings.filterwarnings("ignore")

HYBRID = "GraphGene-Boost (proposed)"


def lgbm(seed):
    return LGBMClassifier(**C.LGBM_PARAMS, random_state=seed, n_jobs=C.N_JOBS)


def model_specs():
    """name -> (estimator factory, feature-set key, is_baseline, is_ablation)"""
    return {
        "Logistic Regression": (lambda s: make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000)), "raw", True, False),
        "Random Forest": (lambda s: RandomForestClassifier(
            n_estimators=300, max_features=50, n_jobs=C.N_JOBS, random_state=s), "raw", True, False),
        "XGBoost": (lambda s: XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, n_jobs=C.N_JOBS, random_state=s, verbosity=0), "raw", True, False),
        "GraphSAGE (end-to-end)": (None, "graph", True, False),
        "LightGBM (raw)": (lgbm, "raw", True, True),
        "LightGBM + embeddings": (lgbm, "raw+emb", False, True),
        "LightGBM + risk score": (lgbm, "raw+score", False, True),
        "LightGBM + emb + score (no GA)": (lgbm, "raw+emb+score", False, True),
        "LightGBM + GA (raw only)": (lgbm, "raw+GA", False, True),
        HYBRID: (lgbm, "full+GA", True, True),
    }


def feature_sets(d):
    emb, score = load_graph_features()
    raw, _, _ = build(d, use_emb=False, use_score=False)
    full, names, groups = build(d, emb, score)
    n_raw = raw.shape[1]
    ga_full = np.load(C.ARTIFACT_DIR / "ga_mask_full.npy")
    ga_raw = np.load(C.ARTIFACT_DIR / "ga_mask_raw.npy")
    sets = {
        "raw": raw,
        "raw+emb": full[:, :-1],
        "raw+score": np.hstack([raw, full[:, -1:]]),
        "raw+emb+score": full,
        "raw+GA": raw[:, ga_raw],
        "full+GA": full[:, ga_full],
    }
    return sets, np.array(names)[ga_full], groups[ga_full]


def run_all(d, sets, seeds):
    g = to_torch(d)
    rows, preds = [], {}
    for name, (factory, fs, _, _) in model_specs().items():
        for s in seeds:
            set_seed(s)
            if fs == "graph":
                with measure() as m:
                    p_all = train_sage(g, d.y, d.train, seed=s)
                prob = p_all[d.test]
            else:
                X = sets[fs]
                est = factory(s)
                with measure() as m:
                    est.fit(X[d.train], d.y[d.train])
                prob = est.predict_proba(X[d.test])[:, 1]
            r = metrics(d.y[d.test], prob, C.THRESHOLD)
            r.update(model=name, seed=s, train_time_s=m["time_s"], peak_mem_mb=m["mem_mb"],
                     n_features=(165 if fs == "graph" else sets[fs].shape[1]))
            rows.append(r)
            preds.setdefault(name, []).append(prob)
            print(f"  {name:32s} seed {s:2d}  F1 {r['f1']:.4f}  t {m['time_s']:.1f}s")
    return pd.DataFrame(rows), preds


def summarize(df, names):
    cols = ["accuracy", "precision", "recall", "f1", "macro_f1", "pr_auc", "roc_auc",
            "train_time_s", "peak_mem_mb", "n_features"]
    g = df[df.model.isin(names)].groupby("model", sort=False)[cols]
    mean, std = g.mean(), g.std().fillna(0)
    out = mean.copy()
    for c in cols:
        out[c] = [f"{a:.4f} ± {b:.4f}" if c not in ("train_time_s", "peak_mem_mb", "n_features")
                  else f"{a:.2f}" for a, b in zip(mean[c], std[c])]
    return out.loc[[n for n in names if n in out.index]], mean


def significance(df, preds, y_test, rng):
    rows = []
    h_f1 = df[df.model == HYBRID].sort_values("seed").f1.to_numpy()
    h_pred = (preds[HYBRID][0] >= C.THRESHOLD).astype(int)
    for name in preds:
        if name == HYBRID:
            continue
        b_f1 = df[df.model == name].sort_values("seed").f1.to_numpy()
        diff = h_f1 - b_f1
        p_w = wilcoxon(h_f1, b_f1).pvalue if np.any(diff != 0) else 1.0
        # McNemar on seed-0 predictions
        b_pred = (preds[name][0] >= C.THRESHOLD).astype(int)
        hc, bc = h_pred == y_test, b_pred == y_test
        n01, n10 = np.sum(hc & ~bc), np.sum(~hc & bc)   # discordant pairs
        stat = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)  # continuity-corrected
        p_m = chi2.sf(stat, df=1)
        # paired bootstrap 95% CI of the F1 difference (seed 0)
        boots = []
        n = len(y_test)
        for _ in range(1000):
            i = rng.integers(0, n, n)
            boots.append(f1_score(y_test[i], h_pred[i]) - f1_score(y_test[i], b_pred[i]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(dict(baseline=name, mean_f1_diff=diff.mean(), wilcoxon_p=p_w,
                         mcnemar_p=p_m, bootstrap_ci_low=lo, bootstrap_ci_high=hi,
                         hybrid_better_seeds=int((diff > 0).sum())))
    return pd.DataFrame(rows)


def per_step_plot(d, preds):
    steps = d.step[d.test]
    yt = d.y[d.test]
    plt.figure(figsize=(8, 4))
    for name, style in ((HYBRID, "-o"), ("Random Forest", "--s"), ("XGBoost", "--^"),
                        ("GraphSAGE (end-to-end)", ":d"), ("Logistic Regression", ":x")):
        p = (preds[name][0] >= C.THRESHOLD).astype(int)
        f1s = [f1_score(yt[steps == t], p[steps == t], zero_division=0) for t in C.TEST_STEPS]
        plt.plot(list(C.TEST_STEPS), f1s, style, label=name, ms=4)
    plt.axvline(43, color="grey", lw=1)
    plt.text(43.2, 0.92, "dark-market\nshutdown", fontsize=8, color="grey")
    plt.xlabel("Test time step"); plt.ylabel("Illicit F1"); plt.ylim(0, 1.0)
    plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(C.FIG_DIR / "per_step_f1.png", dpi=200); plt.close()


def bar_plot(mean, names, fname):
    m = mean.loc[[n for n in names if n in mean.index]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    xs = np.arange(len(m)); w = 0.27
    for i, c in enumerate(["precision", "recall", "f1"]):
        ax.bar(xs + (i - 1) * w, m[c], w, label=c.capitalize())
    ax.set_xticks(xs); ax.set_xticklabels(m.index, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(C.FIG_DIR / fname, dpi=200); plt.close()


def main():
    d = data.load()
    sets, sel_names, sel_groups = feature_sets(d)
    seeds = list(range(C.N_SEEDS))
    df, preds = run_all(d, sets, seeds)
    df.to_csv(C.TABLE_DIR / "runs_all_seeds.csv", index=False)

    specs = model_specs()
    base = [n for n, v in specs.items() if v[2]]
    abl = [n for n, v in specs.items() if v[3]]
    main_tab, mean = summarize(df, base)
    abl_tab, _ = summarize(df, abl)
    main_tab.to_csv(C.TABLE_DIR / "main_results.csv")
    abl_tab.to_csv(C.TABLE_DIR / "ablation.csv")
    print(main_tab[["precision", "recall", "f1", "train_time_s"]])
    print(abl_tab[["precision", "recall", "f1"]])

    sig = significance(df, preds, d.y[d.test], np.random.default_rng(C.SEED))
    sig.to_csv(C.TABLE_DIR / "significance.csv", index=False)
    print(sig)

    per_step_plot(d, preds)
    bar_plot(mean, base, "main_results_bar.png")
    np.save(C.ARTIFACT_DIR / "test_prob_hybrid_seed0.npy", preds[HYBRID][0])
    with open(C.TABLE_DIR / "selected_features.json", "w") as f:
        json.dump({"names": sel_names.tolist(),
                   "groups": pd.Series(sel_groups).value_counts().to_dict()}, f, indent=2)


if __name__ == "__main__":
    main()
