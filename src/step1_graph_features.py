"""Stage 1: GraphSAGE feature extraction.

Produces artifacts/graph_features.npz with
  emb   (n_nodes, 64)  Deep Graph Infomax embeddings (self-supervised)
  score (n_nodes,)     out-of-fold GraphSAGE illicit probability
"""
import json

import numpy as np

import config as C
import data
from features import GRAPH_CACHE
from graph_models import oof_risk_score, to_torch, train_dgi
from utils import measure, set_seed


def main():
    set_seed(C.SEED)
    d = data.load()
    g = to_torch(d)

    print("Training Deep Graph Infomax (GraphSAGE encoder)...")
    with measure() as m_dgi:
        emb = train_dgi(g)
    print(f"  done in {m_dgi['time_s']:.1f}s")

    print("Training out-of-fold GraphSAGE risk score...")
    with measure() as m_oof:
        score = oof_risk_score(g, d)
    print(f"  done in {m_oof['time_s']:.1f}s")

    np.savez_compressed(GRAPH_CACHE, emb=emb, score=score)
    with open(C.TABLE_DIR / "graph_stage_cost.json", "w") as f:
        json.dump({"dgi": m_dgi, "oof_sage": m_oof}, f, indent=2)


if __name__ == "__main__":
    main()
