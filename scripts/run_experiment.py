"""Usage: python scripts/run_experiment.py [--mode proxy|full] [--config configs/default.yaml]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import yaml
from src.experiment import run, PAPER, PAPER_ABL, PAPER_IMP, PAPER_ABST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="proxy", choices=["proxy", "full"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    r = run(cfg, a.mode, a.out)
    print(f"\nMode: {a.mode}   pairs={r['n_pairs']} train={r['n_train']} test={r['n_test']}")
    print(f"\n{'Method':38s}{'Acc':>8s}{'MacroF1':>9s}{'P(H)':>8s}{'R(H)':>8s}{'Paper Acc':>11s}")
    for n, m in r["baselines"].items():
        pa = PAPER.get(n); print(f"{n:38s}{m['accuracy']:8.4f}{m['macro_f1']:9.4f}{m['precision_hallucinated']:8.4f}"
                                 f"{m['recall_hallucinated']:8.4f}{(f'{pa:.4f}' if pa else '-'):>11s}")
    print(f"\n{'Abstention':>10s}{'Retained':>10s}{'Acc':>9s}{'Paper':>9s}")
    for c in r["abstention_curve"]:
        print(f"{c['abstention_budget']*100:9.0f}%{c['retained']:10d}{c['accuracy_on_retained']:9.4f}{PAPER_ABST.get(c['abstention_budget'], float('nan')):9.4f}")
    print(f"\n{'Ablation (RF)':14s}{'Acc':>8s}{'dAcc':>9s}{'Paper Acc':>11s}")
    for k, m in r["ablation"].items():
        print(f"{k:14s}{m['accuracy']:8.4f}{m['delta_accuracy']:9.4f}{PAPER_ABL[k]:11.4f}")
    print(f"\n{'Gini importance':16s}{'Ours':>8s}{'Paper':>8s}")
    for k, v in sorted(r["gini_importance"].items(), key=lambda kv: -kv[1]):
        print(f"{k:16s}{v:8.3f}{PAPER_IMP[k]:8.3f}")
    print(f"\ncorr(s_ent, s_lex) = {r['feature_correlation_ent_lex']:.3f}")
    print(f"feature extraction: {r['ms_per_example']:.2f} ms/example")
    print(f"calibrated thresholds (val only): {r['calibrated_thresholds']}")
    print(f"3-way on test: {r['three_way_on_test']}")

if __name__ == "__main__":
    main()
