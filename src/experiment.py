"""Full experiment (paper Sec. V-VI): baselines, abstention, ablation, importances, timing, figures."""
import json
import os
from typing import Dict

import numpy as np
import yaml
from sklearn.model_selection import train_test_split

from .abstention import calibrate_thresholds, selective_curve, three_way
from .data import build_pairs
from .features import FEATURE_NAMES, FullExtractor, ProxyExtractor, time_per_example
from .models import BASELINES, fit_eval, make_lr, make_rf, cols

PAPER = {  # numbers reported in the paper, kept only for side-by-side comparison
    "Lexical only": 0.7536, "Semantic-only": 0.5672, "NLI-proxy only": 0.8472,
    "Fused - Logistic Regression": 0.8784, "Fused - Random Forest (LEVER-RAG)": 0.9448,
}
PAPER_ABL = {"- s_sem": 0.9400, "- s_ent": 0.7784, "- s_con": 0.9336, "- s_ret": 0.9336, "- s_lex": 0.9352}
PAPER_IMP = {"s_ent": 0.633, "s_lex": 0.203, "s_ret": 0.08, "s_sem": 0.072, "s_con": 0.012}
PAPER_ABST = {0.0: 0.878, 0.1: 0.9084, 0.2: 0.9270, 0.3: 0.9360, 0.4: 0.9373, 0.5: 0.9344}


def run(cfg: Dict, mode: str = "proxy", out_dir: str = "results") -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    pairs = build_pairs(cfg["data"]["path"], cfg["data"]["n_items"], cfg["data"]["seed"])
    y = np.array([p.label for p in pairs])
    groups = np.array(sorted({p.group_id for p in pairs}))
    tr_groups, te_groups = train_test_split(groups, test_size=cfg["split"]["test_size"],
                                            random_state=cfg["split"]["seed"])
    tr = np.array([i for i, p in enumerate(pairs) if p.group_id in set(tr_groups)])
    te = np.array([i for i, p in enumerate(pairs) if p.group_id in set(te_groups)])
    ext = ProxyExtractor() if mode == "proxy" else FullExtractor(**cfg.get("full_mode", {}))
    Xtr = ext.fit_transform([pairs[i] for i in tr])
    Xte = ext.transform([pairs[i] for i in te])
    ytr, yte = y[tr], y[te]
    res: Dict = {"mode": mode, "n_pairs": len(pairs), "n_train": len(tr), "n_test": len(te)}

    # ---- baselines (Sec. V-C / V-E)
    base = {name: fit_eval(make_lr(cfg["logistic_regression"]), Xtr, ytr, Xte, yte, f)
            for name, f in BASELINES.items()}
    lr = make_lr(cfg["logistic_regression"]); rf = make_rf(cfg["random_forest"])
    base["Fused - Logistic Regression"] = fit_eval(lr, Xtr, ytr, Xte, yte, FEATURE_NAMES)
    base["Fused - Random Forest (LEVER-RAG)"] = fit_eval(rf, Xtr, ytr, Xte, yte, FEATURE_NAMES)
    res["baselines"] = base

    # ---- abstention on fused LR (Sec. V-D / V-F)
    p_lr = lr.predict_proba(Xte)[:, 1]
    res["abstention_curve"] = selective_curve(p_lr, yte, cfg["abstention"]["budgets"])
    # thresholds calibrated on a validation slice of the TRAIN set only (never on test)
    fit_groups, val_groups = train_test_split(tr_groups, test_size=0.2, random_state=cfg["split"]["seed"])
    fit_idx = np.array([i for i in tr if pairs[i].group_id in set(fit_groups)])
    val_idx = np.array([i for i in tr if pairs[i].group_id in set(val_groups)])
    cal_ext = ProxyExtractor() if mode == "proxy" else FullExtractor(**cfg.get("full_mode", {}))
    Xfit = cal_ext.fit_transform([pairs[i] for i in fit_idx])
    Xval = cal_ext.transform([pairs[i] for i in val_idx])
    lr_v = make_lr(cfg["logistic_regression"]).fit(Xfit, y[fit_idx])
    th = calibrate_thresholds(lr_v.predict_proba(Xval)[:, 1], y[val_idx])
    res["calibrated_thresholds"] = th
    labels = three_way(p_lr, th["tau_low"], th["tau_high"])
    commit = np.array([l != "Uncertain" for l in labels])
    pred = np.array([1 if l == "Hallucinated" else 0 for l in labels])
    res["three_way_on_test"] = {"coverage": float(commit.mean()),
                                "accuracy_on_committed": float((pred[commit] == yte[commit]).mean()) if commit.any() else None}

    # ---- ablation (Sec. VI): drop one feature, retrain RF
    full = base["Fused - Random Forest (LEVER-RAG)"]
    abl = {}
    for f in FEATURE_NAMES:
        keep = [g for g in FEATURE_NAMES if g != f]
        m = fit_eval(make_rf(cfg["random_forest"]), Xtr, ytr, Xte, yte, keep)
        m["delta_accuracy"] = m["accuracy"] - full["accuracy"]
        m["delta_macro_f1"] = m["macro_f1"] - full["macro_f1"]
        abl["- " + f] = m
    res["ablation"] = abl
    res["gini_importance"] = {f: float(v) for f, v in zip(FEATURE_NAMES, rf.feature_importances_)}
    res["feature_correlation_ent_lex"] = float(np.corrcoef(Xtr[:, 1], Xtr[:, 4])[0, 1])

    # ---- timing (Sec. V-G)
    res["ms_per_example"] = time_per_example(ext, pairs, n=500)

    with open(os.path.join(out_dir, f"results_{mode}.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    with open(os.path.join(out_dir, f"results_{mode}.yaml"), "w") as fh:
        yaml.safe_dump(res, fh, sort_keys=False)
    _figures(res, out_dir, mode)
    return res


def _figures(res, out_dir, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res["baselines"]); acc = [res["baselines"][n]["accuracy"] for n in names]
    f1 = [res["baselines"][n]["macro_f1"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 3.8)); x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, acc, w, label="Accuracy"); ax.bar(x + w / 2, f1, w, label="Macro-F1")
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" - ", "\n") for n in names], fontsize=7, rotation=20)
    ax.set_ylim(0.4, 1.0); ax.legend(); ax.set_title("Baselines vs fused LEVER-RAG (Fig. 2)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"fig2_baselines_{mode}.png"), dpi=150); plt.close(fig)

    cur = res["abstention_curve"]; b = [c["abstention_budget"] * 100 for c in cur]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(b, [c["accuracy_on_retained"] for c in cur], "o-", label="Accuracy on retained")
    ax2 = ax.twinx(); ax2.plot(b, [c["retained"] for c in cur], "s--", color="tab:orange", label="Retained")
    ax.set_xlabel("Abstention budget (%)"); ax.set_ylabel("Accuracy"); ax2.set_ylabel("Examples retained")
    ax.set_title("Selective prediction (Fig. 3)"); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"fig3_selective_{mode}.png"), dpi=150); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ab = res["ablation"]; a1.bar(list(ab), [-v["delta_accuracy"] for v in ab.values()])
    a1.set_title("(a) Accuracy drop when feature removed", fontsize=9); a1.tick_params(axis="x", labelsize=7)
    gi = sorted(res["gini_importance"].items(), key=lambda kv: kv[1])
    a2.barh([k for k, _ in gi], [v for _, v in gi]); a2.set_title("(b) Gini importance (RF)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"fig4_ablation_{mode}.png"), dpi=150); plt.close(fig)
