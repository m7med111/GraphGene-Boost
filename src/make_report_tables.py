"""Convert results/tables/*.csv into LaTeX tables in report/tables/*.tex,
so every number in the paper comes straight from the experiment outputs."""
import json

import numpy as np
import pandas as pd

import config as C

OUT = C.ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
HYB = "GraphGene-Boost (proposed)"


def pm(mean, std, bold=False):
    s = f"{mean:.3f}$\\pm${std:.3f}"
    return f"\\textbf{{{s}}}" if bold else s


def runs():
    return pd.read_csv(C.TABLE_DIR / "runs_all_seeds.csv")


def main_table(df):
    order = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM (raw)",
             "GraphSAGE (end-to-end)", HYB]
    g = df.groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    cols = ["precision", "recall", "f1", "macro_f1", "pr_auc", "roc_auc", "accuracy"]
    best = {c: mean.loc[order, c].idxmax() for c in cols}
    # Per-model RSS deltas were below the sampler's resolution (often 0 MB),
    # so memory is reported as the size of the float32 training matrix instead.
    n_train = 29894
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Test performance (time steps 35--49), illicit class, mean $\pm$ std over 10 seeds. Time is the mean wall-clock fit time of the final classifier; for GraphGene-Boost it excludes the one-off graph and GA stages (Section~\ref{sec:efficiency}). Input is the size of the float32 training matrix.}",
             r"\label{tab:main}", r"\setlength{\tabcolsep}{3pt}", r"\small",
             r"\resizebox{\textwidth}{!}{\begin{tabular}{lccccccc|rrr}", r"\toprule",
             r"Model & Precision & Recall & F1 & Macro-F1 & PR-AUC & ROC-AUC & Accuracy & \#Feat. & Time (s) & Input (MB)\\",
             r"\midrule"]
    for m in order:
        name = r"\textbf{GraphGene-Boost (ours)}" if m == HYB else m
        cells = [pm(mean.loc[m, c], std.loc[m, c], best[c] == m) for c in cols]
        nf = int(mean.loc[m, "n_features"])
        lines.append(f"{name} & " + " & ".join(cells) +
                     f" & {nf} & {mean.loc[m, 'train_time_s']:.1f} & {n_train * nf * 4 / 2**20:.1f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (OUT / "main.tex").write_text("\n".join(lines))


def ablation_table(df):
    rows = [("LightGBM (raw)", "--", "--", "--"),
            ("LightGBM + embeddings", r"\checkmark", "--", "--"),
            ("LightGBM + risk score", "--", r"\checkmark", "--"),
            ("LightGBM + emb + score (no GA)", r"\checkmark", r"\checkmark", "--"),
            ("LightGBM + GA (raw only)", "--", "--", r"\checkmark"),
            (HYB, r"\checkmark", r"\checkmark", r"\checkmark")]
    g = df.groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    base = mean.loc["LightGBM (raw)", "f1"]
    names = [r[0] for r in rows]
    best_f1, best_pr = mean.loc[names, "f1"].idxmax(), mean.loc[names, "pr_auc"].idxmax()
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Ablation study on the test steps (mean $\pm$ std over 10 seeds). $\Delta$F1 is the change against LightGBM on raw features; time is the LightGBM fit time.}",
             r"\label{tab:ablation}", r"\setlength{\tabcolsep}{2.5pt}", r"\footnotesize",
             r"\begin{tabular}{ccc|rcrcr}", r"\toprule",
             r"Emb. & Score & GA & \#Feat. & F1 & $\Delta$F1 & PR-AUC & Time (s)\\", r"\midrule"]
    for m, e, s_, ga in rows:
        f, sd = mean.loc[m, "f1"], std.loc[m, "f1"]
        lines.append(f"{e} & {s_} & {ga} & {int(mean.loc[m, 'n_features'])} & "
                     f"{pm(f, sd, m == best_f1)} & {f - base:+.3f} & "
                     f"{pm(mean.loc[m, 'pr_auc'], std.loc[m, 'pr_auc'], m == best_pr)} & "
                     f"{mean.loc[m, 'train_time_s']:.1f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "ablation.tex").write_text("\n".join(lines))


def fmt_p(p):
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def significance_table(df):
    """F1 tests come from step3 (significance.csv); the PR-AUC Wilcoxon test is
    computed here from the per-seed runs."""
    from scipy.stats import wilcoxon
    s = pd.read_csv(C.TABLE_DIR / "significance.csv")
    h = df[df.model == HYB].sort_values("seed").pr_auc.values
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Statistical significance of GraphGene-Boost against each model over 10 seeds. F1: two-sided Wilcoxon signed-rank test on per-seed F1, McNemar test on seed-0 predictions, and 95\% paired-bootstrap CI (1{,}000 resamples of the seed-0 test set) of the F1 difference. PR-AUC: Wilcoxon test on per-seed PR-AUC. A negative $\Delta$ means the hybrid is worse.}",
             r"\label{tab:sig}", r"\setlength{\tabcolsep}{2pt}", r"\scriptsize",
             r"\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrcrr}", r"\toprule",
             r"Compared with & $\Delta$F1 & Wil. $p$ & McN. $p$ & 95\% CI ($\Delta$F1) & $\Delta$PR-AUC & Wil. $p$\\", r"\midrule"]
    for _, r in s.iterrows():
        b = df[df.model == r.baseline].sort_values("seed").pr_auc.values
        d = h - b
        pp = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        lines.append(f"{r.baseline} & {r.mean_f1_diff:+.3f} & {fmt_p(r.wilcoxon_p)} & "
                     f"{fmt_p(r.mcnemar_p)} & [{r.bootstrap_ci_low:+.3f}, {r.bootstrap_ci_high:+.3f}] & "
                     f"{d.mean():+.3f} & {fmt_p(pp)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "significance.tex").write_text("\n".join(lines))


def summary_json(df):
    """Key numbers used in the prose of the paper."""
    g = df.groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    out = {m: {k: float(mean.loc[m, k]) for k in mean.columns} for m in mean.index}
    for m in std.index:
        out[m]["f1_std"] = float(std.loc[m, "f1"])
    for f in ("ga_summary.json", "graph_stage_cost.json", "selected_features.json"):
        p = C.TABLE_DIR / f
        if p.exists():
            out[f] = json.loads(p.read_text())
    (OUT / "summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    df = runs()
    main_table(df); ablation_table(df); significance_table(df); summary_json(df)
    print("LaTeX tables written to", OUT)
