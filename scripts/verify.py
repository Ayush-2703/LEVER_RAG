"""Compare a local run with reported paper values without treating them as unit-test criteria."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.experiment import PAPER, PAPER_ABST

r = json.load(open("results/results_proxy.json"))
b = r["baselines"]; acc = {k: v["accuracy"] for k, v in b.items()}
print("Paper comparison (descriptive; the paper does not fully specify its pipeline):")
for name, paper_value in PAPER.items():
    print(f"  {name}: local={acc[name]:.4f}, paper={paper_value:.4f}, delta={acc[name] - paper_value:+.4f}")
print("Abstention comparison (descriptive; curve shape is not a correctness assertion):")
curve = {round(x["abstention_budget"], 1): x["accuracy_on_retained"] for x in r["abstention_curve"]}
for budget, paper_value in PAPER_ABST.items():
    value = curve.get(budget)
    if value is not None:
        print(f"  {budget:.0%}: local={value:.4f}, paper={paper_value:.4f}, delta={value - paper_value:+.4f}")
