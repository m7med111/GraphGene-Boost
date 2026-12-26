"""Stage 5: SHAP explainability of the GraphGene-Boost LightGBM.

  shap_summary.png   beeswarm of the 20 most important selected features
  shap_groups.png    mean |SHAP| aggregated per feature group
                     (local / aggregated / embedding / risk score)
  shap_top20.csv, shap_groups.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier

import config as C
import data
from features import build, load_graph_features


def main():
    d = data.load()
    emb, score = load_graph_features()
    full, names, groups = build(d, emb, score)
    mask = np.load(C.ARTIFACT_DIR / "ga_mask_full.npy")
    X, names, groups = full[:, mask], np.array(names)[mask], groups[mask]

    model = LGBMClassifier(**C.LGBM_PARAMS, random_state=0, n_jobs=C.N_JOBS)
    model.fit(X[d.train], d.y[d.train])
    Xt = X[d.test]
    sv = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    imp = np.abs(sv).mean(0)
    top = pd.DataFrame(dict(feature=names, group=groups, mean_abs_shap=imp)) \
        .sort_values("mean_abs_shap", ascending=False)
    top.head(20).to_csv(C.TABLE_DIR / "shap_top20.csv", index=False)

    grp = top.groupby("group").agg(total_abs_shap=("mean_abs_shap", "sum"),
                                   n_features=("feature", "count"))
    grp["share_%"] = 100 * grp.total_abs_shap / grp.total_abs_shap.sum()
    grp = grp.sort_values("total_abs_shap", ascending=False)
    grp.to_csv(C.TABLE_DIR / "shap_groups.csv")
    print(top.head(20)); print(grp)

    shap.summary_plot(sv, Xt, feature_names=list(names), max_display=20, show=False)
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "shap_summary.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(5, 3))
    plt.barh(grp.index[::-1], grp["share_%"][::-1], color="tab:blue")
    for i, (v, n) in enumerate(zip(grp["share_%"][::-1], grp.n_features[::-1])):
        plt.text(v + 0.5, i, f"{v:.1f}%  ({n} feat.)", va="center", fontsize=8)
    plt.xlabel("Share of total mean |SHAP| (%)"); plt.xlim(0, max(grp["share_%"]) * 1.35)
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "shap_groups.png", dpi=200); plt.close()


if __name__ == "__main__":
    main()
