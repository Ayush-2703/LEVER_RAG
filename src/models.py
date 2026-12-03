"""Classifiers and baselines (paper Sec. V-C). Label 1 = Hallucinated."""
from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES

IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}

# Baseline definitions from Sec. V-C (all Logistic Regression on a feature subset)
BASELINES: Dict[str, List[str]] = {
    "Lexical only": ["s_lex"],
    "Semantic-only": ["s_sem"],
    "Semantic + retrieval": ["s_sem", "s_ret"],      # paper's 'Semantic+X' (X unspecified)
    "NLI-proxy only": ["s_ent", "s_con"],
}


def make_lr(cfg=None):
    cfg = cfg or {}
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=cfg.get("max_iter", 1000)))


def make_rf(cfg=None):
    cfg = cfg or {}
    return RandomForestClassifier(n_estimators=cfg.get("n_estimators", 300),
                                  random_state=cfg.get("random_state", 42),
                                  n_jobs=cfg.get("n_jobs", -1))


def cols(names: List[str]) -> List[int]:
    return [IDX[n] for n in names]


def metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision_hallucinated": float(precision_score(y_true, y_pred, pos_label=1)),
        "recall_hallucinated": float(recall_score(y_true, y_pred, pos_label=1)),
    }


def fit_eval(model, Xtr, ytr, Xte, yte, feats: List[str]) -> Dict[str, float]:
    c = cols(feats)
    model.fit(Xtr[:, c], ytr)
    return metrics(yte, model.predict(Xte[:, c]))
