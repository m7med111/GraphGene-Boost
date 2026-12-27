# GraphGene-Boost

**GraphSAGE representations + Genetic-Algorithm feature selection + LightGBM for illicit Bitcoin transaction detection.**

Big Data Analytics (AI 4 203), Winter Semester 2026, final project.

## What it does

1. **Graph representation learning (emerging model: GraphSAGE)**
   * *Deep Graph Infomax* with a 2-layer GraphSAGE encoder gives every transaction a 64-d structural embedding. It is self-supervised (no labels) and is trained only on the training time steps, then applied inductively to the test steps.
   * A supervised GraphSAGE gives each transaction a **graph risk score**. The score is computed *out of fold* (5 folds over time steps), so a node is never scored by a model that saw its own label.
2. **Genetic Algorithm feature selection** over the 230 candidates (165 raw + 64 embedding + 1 risk score). Fitness is the illicit-class F1 on validation steps 29–34 minus a parsimony penalty.
3. **LightGBM** classifier on the selected subset, explained with **SHAP**.

See `results/figures/architecture.png` for the diagram.

## Data

[Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., 2019): 203,769 transactions, 234,355 payment edges, 165 features, 49 time steps. About 2% of nodes are labelled illicit and 21% licit; the rest are unknown.
The code downloads it automatically from the PyTorch Geometric mirror (`https://data.pyg.org/datasets/elliptic`). No Kaggle account is needed.

Split (the standard temporal protocol): **train = time steps 1–34, test = 35–49**. Only training steps are used for any fitting, model selection or GA search. Inside them, steps 1–28 and 29–34 serve as the inner train/validation split for the GA.

## Results

Test set: time steps 35–49, illicit class, mean over 10 seeds.

| Model | F1 | Precision | Recall | PR-AUC | ROC-AUC | Features |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.402 | 0.291 | 0.651 | 0.355 | 0.891 | 165 |
| Random Forest | 0.814 | 0.929 | 0.724 | 0.785 | 0.918 | 165 |
| XGBoost | 0.815 | 0.928 | 0.726 | 0.802 | 0.934 | 165 |
| GraphSAGE (end-to-end) | 0.617 | 0.647 | 0.634 | 0.634 | 0.905 | 165 |
| LightGBM (raw) | **0.820** | 0.939 | **0.728** | 0.807 | 0.940 | 165 |
| **GraphGene-Boost (proposed)** | 0.813 | **0.944** | 0.714 | **0.816** | **0.949** | **106** |

The full results of our run are included, so nothing needs to be re-run to check them:

* `results/tables/`: every table in the report (CSV/JSON)
* `results/figures/`: every figure in the report (PNG)

Running the pipeline (below) reproduces these files.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run

```bash
# optional: keep the ~700 MB raw CSVs outside a synced folder
export BDA_DATA_DIR=/path/to/data        # PowerShell: $env:BDA_DATA_DIR="C:\path\to\data"

python src/run_all.py          # all stages (~2.5-3 h on a Google Colab CPU)
python src/run_all.py 3 5      # only some stages
```

| Stage | Script | Output |
|---|---|---|
| 0 | `make_architecture_diagram.py` | `figures/architecture.png` |
| 1 | `step1_graph_features.py` | DGI embeddings + OOF risk score (`artifacts/`) |
| 2 | `step2_ga_selection.py` | GA masks, `tables/ga_history_*.csv` |
| 3 | `step3_experiments.py` | `main_results.csv`, `ablation.csv`, `significance.csv`, `per_step_f1.png` |
| 4 | `step4_sensitivity.py` | `sens_*.csv/png` |
| 5 | `step5_shap.py` | `shap_summary.png`, `shap_groups.png` |
| 6 | `step6_scalability.py` | `scal_rows.png`, `scal_graph.png` |

Stages depend on the outputs of earlier stages (1 → 2 → 3 → 4/5/6).

## Google Colab

Upload the project folder (or clone it), then run:

```python
!pip install torch_geometric lightgbm xgboost shap
%cd /content/<project-folder>
!python src/run_all.py
```

## Layout

```
README.md         this file
requirements.txt  Python dependencies
src/              pipeline code (config.py holds every hyper-parameter)
results/tables/   result tables (CSV / JSON)
results/figures/  figures used in the report (PNG)
```

Created on the first run: `data/` (downloaded dataset) and `artifacts/` (cached intermediate arrays).
The paper is submitted separately as `GraphGene-Boost_report.pdf`.
