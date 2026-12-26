"""Download and load the Elliptic Bitcoin dataset.

Raw files (downloaded once from the PyG mirror, https://data.pyg.org/datasets/elliptic):
  elliptic_txs_features.csv  txId, time step, 93 local + 72 aggregated features (no header)
  elliptic_txs_classes.csv   txId, class ('1' = illicit, '2' = licit, 'unknown')
  elliptic_txs_edgelist.csv  txId1, txId2 (directed payment flows)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (DATA_DIR, INNER_TRAIN_STEPS, INNER_VAL_STEPS,
                    N_LOCAL_FEATURES, TEST_STEPS, TRAIN_STEPS)

CACHE = DATA_DIR / "elliptic.npz"


@dataclass
class Elliptic:
    x: np.ndarray            # (n_nodes, 165) float32 raw features
    y: np.ndarray            # (n_nodes,) 1 illicit, 0 licit, -1 unknown
    step: np.ndarray         # (n_nodes,) time step 1..49
    edge_index: np.ndarray   # (2, n_edges) int64, directed
    feature_names: list

    # boolean masks over labelled nodes
    def mask(self, steps) -> np.ndarray:
        return np.isin(self.step, list(steps)) & (self.y >= 0)

    @property
    def train(self): return self.mask(TRAIN_STEPS)
    @property
    def test(self): return self.mask(TEST_STEPS)
    @property
    def inner_train(self): return self.mask(INNER_TRAIN_STEPS)
    @property
    def inner_val(self): return self.mask(INNER_VAL_STEPS)


def _download():
    """Use PyG only to fetch the raw CSVs; parsing is done here for full control."""
    from torch_geometric.datasets import EllipticBitcoinDataset
    raw = DATA_DIR / "raw"
    if not (raw / "elliptic_txs_features.csv").exists():
        print("Downloading Elliptic dataset (~200 MB zipped)...")
        EllipticBitcoinDataset(str(DATA_DIR))
    return raw


def feature_names():
    local = [f"local_{i}" for i in range(1, N_LOCAL_FEATURES + 1)]
    agg = [f"agg_{i}" for i in range(1, 73)]
    return local + agg


def load() -> Elliptic:
    if CACHE.exists():
        z = np.load(CACHE)
        return Elliptic(z["x"], z["y"], z["step"], z["edge_index"], feature_names())

    raw = _download()
    feats = pd.read_csv(raw / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(raw / "elliptic_txs_classes.csv")
    edges = pd.read_csv(raw / "elliptic_txs_edgelist.csv")

    tx_ids = feats[0].to_numpy()
    idx = pd.Series(np.arange(len(tx_ids)), index=tx_ids)
    step = feats[1].to_numpy().astype(np.int16)
    x = feats.iloc[:, 2:].to_numpy(dtype=np.float32)

    cls = classes.set_index("txId").loc[tx_ids, "class"].astype(str).to_numpy()
    y = np.full(len(tx_ids), -1, dtype=np.int8)
    y[cls == "1"] = 1
    y[cls == "2"] = 0

    edge_index = np.vstack([idx.loc[edges["txId1"]].to_numpy(),
                            idx.loc[edges["txId2"]].to_numpy()]).astype(np.int64)

    np.savez_compressed(CACHE, x=x, y=y, step=step, edge_index=edge_index)
    return Elliptic(x, y, step, edge_index, feature_names())


if __name__ == "__main__":
    d = load()
    print("nodes", len(d.y), "edges", d.edge_index.shape[1], "features", d.x.shape[1])
    for name in ("train", "test", "inner_train", "inner_val"):
        m = getattr(d, name)
        print(f"{name:12s} labelled={m.sum():6d}  illicit={d.y[m].sum():5d} "
              f"({100 * d.y[m].mean():.1f}%)")
