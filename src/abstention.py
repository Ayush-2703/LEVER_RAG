"""Confidence-based abstention (paper Sec. III decision rule and Sec. V-D)."""
from typing import Dict, List

import numpy as np

SUPPORTED, HALLUCINATED, UNCERTAIN = "Supported", "Hallucinated", "Uncertain"


def confidence(p_hallucinated: np.ndarray) -> np.ndarray:
    """|p(Supported|x) - 0.5| * 2, where p(Supported|x) = 1 - p(Hallucinated|x)."""
    return np.abs((1.0 - p_hallucinated) - 0.5) * 2.0


def three_way(p_hallucinated: np.ndarray, tau_low: float, tau_high: float) -> List[str]:
    """p>=tau_high -> Hallucinated; p<=tau_low -> Supported; otherwise Uncertain (abstain)."""
    assert 0.0 <= tau_low <= tau_high <= 1.0
    out = []
    for p in p_hallucinated:
        out.append(HALLUCINATED if p >= tau_high else SUPPORTED if p <= tau_low else UNCERTAIN)
    return out


def selective_curve(p_hallucinated: np.ndarray, y_true: np.ndarray, budgets: List[float]) -> List[Dict]:
    """Abstain on the least-confident b% of examples; report accuracy on the retained rest."""
    p_hallucinated = np.asarray(p_hallucinated)
    y_true = np.asarray(y_true)
    if p_hallucinated.ndim != 1 or y_true.ndim != 1:
        raise ValueError("p_hallucinated and y_true must be one-dimensional")
    if p_hallucinated.size == 0:
        raise ValueError("p_hallucinated and y_true must not be empty")
    if p_hallucinated.size != y_true.size:
        raise ValueError("p_hallucinated and y_true must have the same length")
    if not np.isfinite(p_hallucinated).all() or np.any((p_hallucinated < 0.0) | (p_hallucinated > 1.0)):
        raise ValueError("p_hallucinated values must be finite probabilities in [0, 1]")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true values must be binary labels (0 or 1)")

    budgets = list(budgets)
    if not budgets:
        raise ValueError("budgets must contain at least one abstention budget")
    if any(not np.isfinite(b) or b < 0.0 or b >= 1.0 for b in budgets):
        raise ValueError("abstention budgets must be finite values in [0, 1)")

    y_pred = (p_hallucinated >= 0.5).astype(int)
    order = np.argsort(-confidence(p_hallucinated), kind="stable")  # most confident first
    n = len(y_true)
    rows = []
    for b in budgets:
        keep = n - int(round(b * n))
        idx = order[:keep]
        rows.append({"abstention_budget": b, "retained": int(keep),
                     "accuracy_on_retained": float((y_pred[idx] == y_true[idx]).mean())})
    return rows


def calibrate_thresholds(p_val: np.ndarray, y_val: np.ndarray, target_acc: float = 0.95,
                         grid: int = 50) -> Dict[str, float]:
    """Pick (tau_low, tau_high) on a validation set: the widest commit region whose committed-accuracy
    stays >= target_acc (Sec. III: thresholds learned by validation-set calibration)."""
    best = {"tau_low": 0.5, "tau_high": 0.5, "coverage": 0.0, "accuracy": float("nan")}
    for lo in np.linspace(0.0, 0.5, grid):
        for hi in np.linspace(0.5, 1.0, grid):
            commit = (p_val <= lo) | (p_val >= hi)
            if commit.sum() == 0:
                continue
            pred = (p_val >= hi).astype(int)
            acc = float((pred[commit] == y_val[commit]).mean())
            cov = float(commit.mean())
            if acc >= target_acc and cov > best["coverage"]:
                best = {"tau_low": float(lo), "tau_high": float(hi), "coverage": cov, "accuracy": acc}
    return best
