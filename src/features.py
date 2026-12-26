"""Build the feature matrix used by the hybrid and its ablations."""
import numpy as np

import config as C

GRAPH_CACHE = C.ARTIFACT_DIR / "graph_features.npz"


def load_graph_features():
    z = np.load(GRAPH_CACHE)
    return z["emb"], z["score"]


def build(d, emb=None, score=None, use_emb=True, use_score=True):
    """[raw 165 | DGI embedding 64 | GraphSAGE risk score 1] -> X, names, group."""
    blocks, names, groups = [d.x], list(d.feature_names), \
        ["local" if n.startswith("local") else "aggregated" for n in d.feature_names]
    if use_emb:
        blocks.append(emb)
        names += [f"emb_{i}" for i in range(emb.shape[1])]
        groups += ["embedding"] * emb.shape[1]
    if use_score:
        blocks.append(score[:, None])
        names.append("sage_risk_score")
        groups.append("risk_score")
    return np.hstack(blocks).astype(np.float32), names, np.array(groups)
