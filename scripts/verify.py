"""Compares results/results_proxy.json to the paper's reported numbers and states plainly what matches."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.experiment import PAPER, PAPER_IMP

r = json.load(open("results/results_proxy.json"))
b = r["baselines"]; acc = {k: v["accuracy"] for k, v in b.items()}
checks = []
order = ["Semantic-only", "Lexical only", "NLI-proxy only", "Fused - Logistic Regression", "Fused - Random Forest (LEVER-RAG)"]
checks.append(("method ordering matches paper", all(acc[order[i]] < acc[order[i + 1]] for i in range(len(order) - 1))))
checks.append(("every baseline within 2 pts of paper accuracy", all(abs(acc[k] - PAPER[k]) <= 0.02 for k in PAPER)))
top = max(r["gini_importance"], key=r["gini_importance"].get)
checks.append(("s_ent has top Gini importance", top == "s_ent"))
checks.append(("removing s_ent causes largest ablation drop", min(r["ablation"], key=lambda k: r["ablation"][k]["delta_accuracy"]) == "- s_ent"))
c = [x["accuracy_on_retained"] for x in r["abstention_curve"]]
checks.append(("accuracy-on-retained rises from 0% to 40% abstention", c[4] > c[0]))
checks.append(("abstention dip at 50% (paper observed one)", c[5] < c[4]))
for name, ok in checks:
    print(("PASS  " if ok else "FAIL  ") + name)
