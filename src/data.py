"""Data loading (paper Sec. V-A): HaluEval QA -> 5,000 labelled evidence-answer pairs."""
import json
import random
from dataclasses import dataclass
from typing import List

SUPPORTED, HALLUCINATED = 0, 1


@dataclass
class Pair:
    question: str
    evidence: str
    answer: str
    label: int  # 0 = Supported, 1 = Hallucinated
    group_id: int = -1  # source HaluEval row; keep both answers in one split


def load_halueval(path: str) -> List[dict]:
    """HaluEval's qa_data.json is JSON-lines: knowledge/question/right_answer/hallucinated_answer."""
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def build_pairs(path: str, n_items: int = 2500, seed: int = 42) -> List[Pair]:
    """Sample n_items at random (seed fixed) and emit one Supported + one Hallucinated pair per item."""
    rows = load_halueval(path)
    rng = random.Random(seed)
    idx = rng.sample(range(len(rows)), n_items)
    pairs: List[Pair] = []
    for i in idx:
        r = rows[i]
        pairs.append(Pair(r["question"], r["knowledge"], r["right_answer"], SUPPORTED, i))
        pairs.append(Pair(r["question"], r["knowledge"], r["hallucinated_answer"], HALLUCINATED, i))
    return pairs
