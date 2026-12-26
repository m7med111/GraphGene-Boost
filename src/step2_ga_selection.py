"""Stage 2: Genetic-Algorithm feature selection over [raw | embedding | risk score].

Two GA runs are made (both use only training time steps):
  * full   : candidates = raw + embedding + risk score   -> the proposed hybrid
  * raw    : candidates = raw features only              -> ablation "raw + GA"
"""
import json

import numpy as np
import pandas as pd

import config as C
import data
from features import build, load_graph_features
from ga import GeneticSelector
from utils import measure, set_seed


def run_ga(d, X, names, tag, lam=C.GA_LAMBDA, seed=C.SEED, verbose=True):
    ga = GeneticSelector(lam=lam, seed=seed, verbose=verbose)
    with measure() as m:
        ga.fit(X[d.inner_train], d.y[d.inner_train], X[d.inner_val], d.y[d.inner_val],
               seed_masks=[np.ones(X.shape[1], bool)])
    return ga, m


def main():
    set_seed(C.SEED)
    d = data.load()
    emb, score = load_graph_features()
    out = {}
    for tag, use_graph in (("full", True), ("raw", False)):
        X, names, groups = build(d, emb, score, use_emb=use_graph, use_score=use_graph)
        print(f"GA run '{tag}' over {X.shape[1]} candidate features")
        ga, m = run_ga(d, X, names, tag)
        np.save(C.ARTIFACT_DIR / f"ga_mask_{tag}.npy", ga.best_mask_)
        pd.DataFrame(ga.history).to_csv(C.TABLE_DIR / f"ga_history_{tag}.csv", index=False)
        kept = groups[ga.best_mask_]
        out[tag] = {"n_candidates": int(X.shape[1]), "n_selected": int(ga.best_mask_.sum()),
                    "selected_by_group": {g: int((kept == g).sum()) for g in np.unique(groups)},
                    "ga_time_s": m["time_s"], "fitness_evaluations": len(ga.cache)}
        print(json.dumps(out[tag], indent=2))
    with open(C.TABLE_DIR / "ga_summary.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
