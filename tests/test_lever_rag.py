import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.abstention import confidence, three_way, selective_curve, calibrate_thresholds
from src.data import Pair, build_pairs
from src.features import (ProxyExtractor, rouge_l, coverage, negation_mismatch, lcs_len, FEATURE_NAMES)

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "qa_data.json")


def test_rouge_l_identity_and_disjoint():
    assert abs(rouge_l("the cat sat", "the cat sat") - 1.0) < 1e-9
    assert rouge_l("alpha beta", "gamma delta") == 0.0
    assert lcs_len(list("abcde"), list("ace")) == 3


def test_coverage_and_negation():
    assert coverage("Paris France", "Paris is the capital of France") == 1.0
    assert coverage("Berlin Germany", "Paris is the capital of France") == 0.0
    assert negation_mismatch("It is not true", "It is true") == 1.0
    assert negation_mismatch("It is not true", "It isn't true") == 0.0


def test_feature_shape_and_range():
    ps = [Pair("Who?", "Alice founded Acme in 1990.", "Alice", 0), Pair("Who?", "Alice founded Acme in 1990.", "Bob did not", 1)]
    X = ProxyExtractor().fit_transform(ps)
    assert X.shape == (2, len(FEATURE_NAMES))
    assert np.all(X >= 0) and np.all(X <= 1.0 + 1e-9)
    assert X[0, 1] > X[1, 1]  # supported answer is better covered


def test_confidence_and_three_way():
    p = np.array([0.0, 0.5, 1.0])
    assert np.allclose(confidence(p), [1.0, 0.0, 1.0])
    assert three_way(np.array([0.1, 0.5, 0.9]), 0.3, 0.7) == ["Supported", "Uncertain", "Hallucinated"]


def test_selective_curve_monotone_when_confidence_informative():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.8 + 0.1 + rng.normal(0, 0.25, 2000), 0, 1)
    c = selective_curve(p, y, [0.0, 0.3, 0.6])
    assert c[0]["retained"] == 2000 and c[2]["retained"] == 800
    assert c[2]["accuracy_on_retained"] >= c[0]["accuracy_on_retained"]


def test_threshold_calibration_respects_target():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    p = np.clip(y * 0.8 + 0.1 + rng.normal(0, 0.2, 1000), 0, 1)
    th = calibrate_thresholds(p, y, target_acc=0.95)
    assert th["tau_low"] <= th["tau_high"] and th["accuracy"] >= 0.95


def test_dataset_construction():
    if not os.path.exists(DATA):
        return
    pairs = build_pairs(DATA, 2500, 42)
    assert len(pairs) == 5000 and sum(p.label for p in pairs) == 2500
    assert pairs[0].evidence == pairs[1].evidence and pairs[0].label != pairs[1].label
