"""Central configuration for the GraphGene-Boost project.

Every script imports its paths and hyper-parameters from here, so an experiment
can be changed in one place.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The raw Elliptic CSVs are ~700 MB. Point BDA_DATA_DIR somewhere outside a
# synced folder (OneDrive, Google Drive) if you do not want them uploaded.
DATA_DIR = Path(os.environ.get("BDA_DATA_DIR", ROOT / "data"))
ARTIFACT_DIR = ROOT / "artifacts"          # cached intermediate arrays
RESULTS_DIR = ROOT / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
for d in (DATA_DIR, ARTIFACT_DIR, TABLE_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SEEDS = 10                 # repetitions used for the significance tests
N_JOBS = os.cpu_count() or 4

# ---- temporal split (Weber et al., 2019 protocol) -------------------------
TRAIN_STEPS = range(1, 35)   # time steps 1..34 -> training
INNER_TRAIN_STEPS = range(1, 29)   # inner split used by the GA fitness
INNER_VAL_STEPS = range(29, 35)
TEST_STEPS = range(35, 50)   # time steps 35..49 -> test (never touched before evaluation)
N_LOCAL_FEATURES = 93        # columns 2..94 of the CSV (time step excluded)
N_AGG_FEATURES = 72

# ---- graph stage ----------------------------------------------------------
EMB_DIM = 64                 # Deep Graph Infomax embedding size
DGI_HIDDEN = 128
DGI_EPOCHS = 30                # each epoch = one update per training time step (34)
DGI_LR = 1e-3
SAGE_HIDDEN = 128
SAGE_EPOCHS = 40               # each epoch = one update per time step
SAGE_LR = 5e-3
SAGE_DROPOUT = 0.3
OOF_FOLDS = 5                # folds (over time steps) for the out-of-fold risk score

# ---- genetic algorithm ----------------------------------------------------
GA_POP = 20
GA_GENERATIONS = 15
GA_CROSSOVER = 0.9
GA_ELITE = 2
GA_TOURNAMENT = 3
GA_LAMBDA = 0.02             # parsimony penalty per fraction of features kept
GA_INIT_KEEP = 0.5           # initial probability that a feature is switched on

# ---- final LightGBM -------------------------------------------------------
LGBM_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
)
# cheaper model used inside the GA fitness function
LGBM_FAST_PARAMS = dict(n_estimators=80, learning_rate=0.15, num_leaves=15, colsample_bytree=0.7, verbose=-1)
THRESHOLD = 0.5
