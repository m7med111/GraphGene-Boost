"""Run the full GraphGene-Boost pipeline end to end.

    python src/run_all.py            # everything
    python src/run_all.py 3 5        # only stages 3 and 5
"""
import sys
import time

import make_architecture_diagram
import step1_graph_features
import step2_ga_selection
import step3_experiments
import step4_sensitivity
import step5_shap
import step6_scalability

STAGES = {
    0: ("architecture diagram", make_architecture_diagram.main),
    1: ("GraphSAGE embeddings + risk score", step1_graph_features.main),
    2: ("genetic-algorithm feature selection", step2_ga_selection.main),
    3: ("baselines, ablation, significance", step3_experiments.main),
    4: ("sensitivity analysis", step4_sensitivity.main),
    5: ("SHAP explainability", step5_shap.main),
    6: ("scalability", step6_scalability.main),
}

if __name__ == "__main__":
    todo = [int(a) for a in sys.argv[1:]] or sorted(STAGES)
    for k in todo:
        name, fn = STAGES[k]
        print(f"\n===== Stage {k}: {name} =====", flush=True)
        t0 = time.time()
        fn()
        print(f"===== Stage {k} finished in {time.time() - t0:.0f}s =====", flush=True)
