"""GraphSAGE models used by GraphGene-Boost.

1. SAGEEncoder + Deep Graph Infomax (DGI): self-supervised node embeddings.
   No labels are used, so the embeddings cannot leak label information into the
   downstream classifier. The encoder is trained on the training time steps only
   and then applied inductively to the test steps (GraphSAGE is inductive).

2. SAGEClassifier: a supervised 2-layer GraphSAGE. It is used
   (a) as the "emerging model" baseline (end-to-end GraphSAGE), and
   (b) out-of-fold, to produce a "graph risk score" feature for every training
       node from a model that never saw that node's label.

Memory: in Elliptic every edge connects two transactions of the same time step,
so the graph is a union of 49 disconnected sub-graphs (~4k nodes each). All
training and inference is done one time step at a time (a natural mini-batch).
This is mathematically identical to full-graph message passing but needs only a
fraction of the memory, so it runs on an 8 GB laptop.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import DeepGraphInfomax, SAGEConv
from torch_geometric.utils import to_undirected

import config as C

torch.set_num_threads(C.N_JOBS)


def standardize(x, fit_mask):
    mu = x[fit_mask].mean(0)
    sd = x[fit_mask].std(0) + 1e-6
    return ((x - mu) / sd).astype(np.float32)


class StepGraphs:
    """Per-time-step sub-graphs: graphs[t] = (node_index, x_t, edge_index_t)."""

    def __init__(self, d):
        src, dst = d.edge_index
        assert (d.step[src] == d.step[dst]).all(), "found an edge across time steps"
        train_nodes = np.isin(d.step, list(C.TRAIN_STEPS))
        x = standardize(d.x, train_nodes)
        self.n = len(d.y)
        self.in_dim = x.shape[1]
        self.graphs = {}
        for t in np.unique(d.step):
            nodes = np.where(d.step == t)[0]
            local = np.full(self.n, -1, dtype=np.int64)
            local[nodes] = np.arange(len(nodes))
            em = d.step[src] == t
            ei = torch.from_numpy(np.vstack([local[src[em]], local[dst[em]]]))
            self.graphs[int(t)] = (nodes, torch.from_numpy(x[nodes]),
                                   to_undirected(ei, num_nodes=len(nodes)))


def to_torch(d):
    return StepGraphs(d)


class SAGEEncoder(nn.Module):
    def __init__(self, in_dim, hidden=C.DGI_HIDDEN, out=C.EMB_DIM):
        super().__init__()
        self.c1 = SAGEConv(in_dim, hidden)
        self.c2 = SAGEConv(hidden, out)
        self.a1 = nn.PReLU(hidden)
        self.a2 = nn.PReLU(out)

    def forward(self, x, ei):
        return self.a2(self.c2(self.a1(self.c1(x, ei)), ei))


def _corrupt(x, ei):
    return x[torch.randperm(x.size(0))], ei


def _summary(z, *args, **kwargs):
    return torch.sigmoid(z.mean(0))


def train_dgi(g: StepGraphs, emb_dim=C.EMB_DIM, epochs=C.DGI_EPOCHS, seed=C.SEED,
              verbose=True):
    """Train DGI on the training-step graphs (one graph per update), embed all nodes."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DeepGraphInfomax(hidden_channels=emb_dim,
                             encoder=SAGEEncoder(g.in_dim, out=emb_dim),
                             summary=_summary, corruption=_corrupt)
    opt = torch.optim.Adam(model.parameters(), lr=C.DGI_LR)
    steps = list(C.TRAIN_STEPS)
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for t in rng.permutation(steps):
            _, x, ei = g.graphs[int(t)]
            opt.zero_grad()
            pos, neg, s = model(x, ei)
            loss = model.loss(pos, neg, s)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"  DGI epoch {ep:3d} loss {np.mean(losses):.4f}", flush=True)
    model.eval()
    z = np.zeros((g.n, emb_dim), dtype=np.float32)
    with torch.no_grad():
        for nodes, x, ei in g.graphs.values():   # inductive: unseen steps too
            z[nodes] = model.encoder(x, ei).numpy()
    return z


class SAGEClassifier(nn.Module):
    def __init__(self, in_dim, hidden=C.SAGE_HIDDEN, dropout=C.SAGE_DROPOUT):
        super().__init__()
        self.c1 = SAGEConv(in_dim, hidden)
        self.c2 = SAGEConv(hidden, hidden // 2)
        self.out = nn.Linear(hidden // 2, 2)
        self.dropout = dropout

    def forward(self, x, ei):
        h = F.dropout(F.relu(self.c1(x, ei)), self.dropout, self.training)
        h = F.dropout(F.relu(self.c2(h, ei)), self.dropout, self.training)
        return self.out(h)


def train_sage(g: StepGraphs, y, fit_mask, epochs=C.SAGE_EPOCHS, seed=C.SEED):
    """Train a supervised GraphSAGE on the labelled nodes in `fit_mask`
    (one time-step graph per update). Class weights 0.3/0.7 follow Weber et
    al. (2019). Returns P(illicit) for every node."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SAGEClassifier(g.in_dim)
    opt = torch.optim.Adam(model.parameters(), lr=C.SAGE_LR, weight_decay=5e-4)
    w = torch.tensor([0.3, 0.7])
    batches = []
    for t, (nodes, x, ei) in g.graphs.items():
        m = fit_mask[nodes]
        if m.any():
            batches.append((x, ei, torch.from_numpy(m),
                            torch.from_numpy(np.clip(y[nodes], 0, 1).astype(np.int64))))
    for _ in range(epochs):
        model.train()
        for i in rng.permutation(len(batches)):
            x, ei, m, yt = batches[i]
            opt.zero_grad()
            loss = F.cross_entropy(model(x, ei)[m], yt[m], weight=w)
            loss.backward()
            opt.step()
    model.eval()
    p = np.zeros(g.n, dtype=np.float32)
    with torch.no_grad():
        for nodes, x, ei in g.graphs.values():
            p[nodes] = torch.softmax(model(x, ei), 1)[:, 1].numpy()
    return p


def oof_risk_score(g: StepGraphs, d, seed=C.SEED, verbose=True):
    """Out-of-fold GraphSAGE probability.

    Training time steps are split into OOF_FOLDS groups (step % OOF_FOLDS).
    Each training node is scored by the model trained on the other groups, so
    no node's own label (nor any label in its neighbourhood, because edges stay
    within one time step) is used to compute its score. Test nodes get the
    average of the fold models' probabilities."""
    score = np.zeros(len(d.y), dtype=np.float32)
    test_acc = np.zeros(len(d.y), dtype=np.float32)
    train_steps = np.isin(d.step, list(C.TRAIN_STEPS))
    for k in range(C.OOF_FOLDS):
        held_out = train_steps & (d.step % C.OOF_FOLDS == k)
        fit = d.train & ~held_out
        p = train_sage(g, d.y, fit, seed=seed + k)
        score[held_out] = p[held_out]
        test_acc += p / C.OOF_FOLDS
        if verbose:
            print(f"  OOF fold {k + 1}/{C.OOF_FOLDS} done", flush=True)
    score[~train_steps] = test_acc[~train_steps]
    return score
