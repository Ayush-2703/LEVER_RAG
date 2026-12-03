"""Feature extraction (paper Sec. III & V-B): x = [s_sem, s_ent, s_con, s_ret, s_lex].

Two extractors share one interface:
  ProxyExtractor : classical, no-download proxies (the run reported in the paper).
  FullExtractor  : Sentence-BERT + NLI cross-encoder (the architecture the paper proposes).
"""
import re
import time
from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import Pair

FEATURE_NAMES = ["s_sem", "s_ent", "s_con", "s_ret", "s_lex"]

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset("""a an the and or but if of in on at to for from by with as is are was were be been being
am do does did has have had it its this that these those there here which who whom whose what when where why how
he she they we you i his her their our your my them him us not no nor so than then too very can could will would
shall should may might must about into over under out up down off than also just""".split())
NEGATIONS = frozenset(["not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot", "without",
                       "n't", "nowhere", "hardly", "barely"])


def tokenize(text: str) -> List[str]:
    text = text.lower().replace("n't", " not")
    return _TOKEN.findall(text)


def content_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def has_negation(text: str) -> bool:
    return any(t in NEGATIONS for t in tokenize(text))


def lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(answer: str, evidence: str) -> float:
    """ROUGE-L F-score (LCS based, beta=1), answer vs evidence."""
    a, e = tokenize(answer), tokenize(evidence)
    lcs = lcs_len(a, e)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(e)
    return 2 * p * r / (p + r)


def coverage(answer: str, evidence: str) -> float:
    """s_ent proxy: fraction of non-trivial answer tokens present in the evidence."""
    a = content_tokens(answer)
    if not a:
        return 0.0
    ev = set(content_tokens(evidence))
    return sum(t in ev for t in a) / len(a)


def negation_mismatch(answer: str, evidence: str) -> float:
    """s_con proxy: negation(answer) XOR negation(evidence)."""
    return float(has_negation(answer) != has_negation(evidence))


class ProxyExtractor:
    name = "proxy"

    def __init__(self):
        self.tfidf = None

    def fit(self, pairs: Sequence[Pair]):
        """Fit the TF-IDF vocabulary on all texts (unsupervised; no labels are used)."""
        corpus = [p.evidence for p in pairs] + [p.answer for p in pairs] + [p.question for p in pairs]
        self.tfidf = TfidfVectorizer(token_pattern=r"[A-Za-z0-9]+", lowercase=True).fit(corpus)
        return self

    def _cos(self, xs: List[str], ys: List[str]) -> np.ndarray:
        A, B = self.tfidf.transform(xs), self.tfidf.transform(ys)  # rows are L2-normalised
        return np.asarray(A.multiply(B).sum(axis=1)).ravel()

    def transform(self, pairs: Sequence[Pair]) -> np.ndarray:
        ans = [p.answer for p in pairs]
        ev = [p.evidence for p in pairs]
        qs = [p.question for p in pairs]
        s_sem = self._cos(ans, ev)
        s_ret = self._cos(qs, ev)
        s_ent = np.array([coverage(a, e) for a, e in zip(ans, ev)])
        s_con = np.array([negation_mismatch(a, e) for a, e in zip(ans, ev)])
        s_lex = np.array([rouge_l(a, e) for a, e in zip(ans, ev)])
        return np.column_stack([s_sem, s_ent, s_con, s_ret, s_lex])

    def fit_transform(self, pairs):
        return self.fit(pairs).transform(pairs)


class FullExtractor:
    """Sentence-BERT cosine + NLI entail/contradict + retriever similarity + ROUGE-L.
    Requires: sentence-transformers, transformers, torch and network access to download weights."""
    name = "full"

    def __init__(self, sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 nli_model: str = "cross-encoder/nli-deberta-v3-base", batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer, CrossEncoder
        except ImportError as e:  # pragma: no cover
            raise ImportError("Full mode needs: pip install sentence-transformers torch") from e
        self.sbert = SentenceTransformer(sbert_model)
        self.nli = CrossEncoder(nli_model)
        self.batch_size = batch_size
        # cross-encoder/nli-* models output logits in this order:
        self.label_order = ["contradiction", "entailment", "neutral"]
        cfg = getattr(self.nli.model.config, "id2label", None)
        if cfg:
            self.label_order = [cfg[i].lower() for i in range(len(cfg))]

    def fit(self, pairs):  # nothing to fit; pretrained models
        return self

    def transform(self, pairs: Sequence[Pair]) -> np.ndarray:
        from scipy.special import softmax
        ans = [p.answer for p in pairs]
        ev = [p.evidence for p in pairs]
        qs = [p.question for p in pairs]
        enc = lambda t: self.sbert.encode(t, batch_size=self.batch_size, normalize_embeddings=True,
                                          show_progress_bar=False)
        ea, ee, eq = enc(ans), enc(ev), enc(qs)
        s_sem = (ea * ee).sum(1)          # cosine (embeddings are unit-norm)
        s_ret = (eq * ee).sum(1)          # dense-retriever similarity q <-> E
        logits = self.nli.predict(list(zip(ev, ans)), batch_size=self.batch_size, show_progress_bar=False)
        probs = softmax(np.asarray(logits), axis=1)   # premise = E, hypothesis = A
        s_ent = probs[:, self.label_order.index("entailment")]
        s_con = probs[:, self.label_order.index("contradiction")]
        s_lex = np.array([rouge_l(a, e) for a, e in zip(ans, ev)])
        return np.column_stack([s_sem, s_ent, s_con, s_ret, s_lex])

    def fit_transform(self, pairs):
        return self.transform(pairs)


def time_per_example(extractor, pairs: Sequence[Pair], n: int = 500) -> float:
    """Average feature-extraction time in ms/example (paper Sec. V-G)."""
    sub = list(pairs[:n])
    t0 = time.perf_counter()
    extractor.transform(sub)
    return (time.perf_counter() - t0) * 1000.0 / len(sub)
