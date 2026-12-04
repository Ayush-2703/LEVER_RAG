<div align="center">

![LEVER-RAG](https://capsule-render.vercel.app/api?type=waving&color=0:020617,50:1E3A8A,100:5B21B6&height=250&section=header&text=LEVER-RAG&fontSize=60&fontColor=ffffff&fontAlignY=36&animation=fadeIn&desc=Light-Weight%20Explainable%20Verification%20for%20RAG%20Hallucinations&descSize=22&descAlignY=58)

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Fused%20RF%20Accuracy-94.24%25-10B981?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Paper-STSD--2026-5B21B6?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge"/>
</p>

<p>
  <a href="https://github.com/Ayush-2703/LEVER_RAG/actions/workflows/tests.yml"><img src="https://github.com/Ayush-2703/LEVER_RAG/actions/workflows/tests.yml/badge.svg"/></a>
  <img src="https://img.shields.io/badge/dataset-HaluEval%20QA-0A66C2.svg?style=flat-square"/>
  <img src="https://img.shields.io/badge/mode-no%20model%20downloads-46A6E0.svg?style=flat-square"/>
</p>

<p>
  <img src="https://img.shields.io/github/stars/Ayush-2703/LEVER_RAG?style=social"/>
  <img src="https://img.shields.io/github/forks/Ayush-2703/LEVER_RAG?style=social"/>
  <img src="https://img.shields.io/github/watchers/Ayush-2703/LEVER_RAG?style=social"/>
</p>

<br/>

**A five-signal, fully interpretable hallucination verifier for RAG — with calibrated abstention, an honest reproduction of the paper, and no heavyweight LLM-as-a-judge in the loop.**

<br/>

[![Read the Paper](https://img.shields.io/badge/Read-the%20Paper-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](docs/LEVER-RAG.pdf)
[![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Ayush-2703/LEVER_RAG)

<br/>

**Made with ❤️ by [Ayush Kumar Singh](https://github.com/Ayush-2703) & Garima Srivastava**

</div>

---

## 📌 Table of Contents

- [Why This Repository](#-why-this-repository)
- [How It Works](#-how-it-works)
- [Results](#-results)
- [Known Differences & Honest Notes](#-known-differences--honest-notes)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Testing & CI](#-testing--ci)
- [Configuration](#-configuration)
- [Limitations & Future Work](#-limitations--future-work)
- [Citing](#-citing)
- [License](#-license)
- [Author](#-author)

---

## 🎯 Why This Repository

Retrieval-Augmented Generation reduces hallucination but does not eliminate it: retrieval can return irrelevant or conflicting evidence, and the generator can still ignore or misread it. A post-generation verification layer is needed — but LLM-as-a-judge approaches are slow, costly, and opaque.

**LEVER-RAG** frames verification as a small supervised classification problem over five complementary, human-readable signals, and lets the model say *"I'm not sure"* instead of guessing.

| What you'll find here | What you won't find here |
|---|---|
| ✅ A reproduction run with transparent side-by-side paper comparisons (`scripts/verify.py`) | ❌ Claims that quietly differ from the code |
| ✅ A single command that reproduces the reported run with **zero model downloads** | ❌ A pipeline that only works on the author's machine |
| ✅ Ablation and Gini importance for every feature | ❌ A final number with no explanation of where it came from |
| ✅ Confidence-based abstention with **validation-calibrated** thresholds | ❌ Thresholds pulled from thin air |
| ✅ Failed checks reported as failures, and untested code labelled untested | ❌ Cherry-picked or smoothed-over results |
| ✅ Unit tests and GitHub Actions CI on every push and PR | ❌ "Trust me, it works" |

> **TL;DR** — On a 5,000-pair subset of HaluEval QA, a fused Random Forest over five interpretable features reaches **94.24% accuracy / 0.942 macro-F1** in this reproduction (paper: 94.48%), versus 85.36% for the best single signal. The entailment-style feature carries most of the weight, and abstaining on the least-confident 40% of cases lifts accuracy on the retained set to **96.9%**.

---

## 🧠 How It Works

Each *(question, evidence, answer)* triple is mapped to a five-dimensional feature vector, classified by a lightweight model, and routed through a three-way decision rule.

```
 (question q, evidence E, answer A)
                │
                ▼
┌────────────────────────────────────────────────────────────────┐
│ Feature extraction      x = [ s_sem, s_ent, s_con, s_ret, s_lex ] │
│                                                                │
│  s_sem   semantic similarity       answer ↔ evidence           │
│  s_ent   entailment-style support  is A supported by E?        │
│  s_con   contradiction signal      does A conflict with E?     │
│  s_ret   retrieval relevance       question ↔ evidence         │
│  s_lex   lexical support           ROUGE-L (LCS F-score)       │
└────────────────────────────────────────────────────────────────┘
                │
                ▼
     Logistic Regression  /  Random Forest     →  p(Hallucinated | x)
                │
                ▼
   confidence = |p(Supported | x) − 0.5| × 2
                │
                ▼
  p ≥ τ_high  →  Hallucinated
  p ≤ τ_low   →  Supported
  otherwise   →  Uncertain  (abstain)
```

### Two extractors, one interface

| | **Proxy mode** (reported run) | **Full mode** (proposed architecture) |
|---|---|---|
| `s_sem` | TF-IDF cosine, answer ↔ evidence | Sentence-BERT cosine (`all-MiniLM-L6-v2`) |
| `s_ent` | Content-token coverage of the answer in the evidence | NLI cross-encoder entailment (`nli-deberta-v3-base`) |
| `s_con` | Negation mismatch between answer and evidence | NLI cross-encoder contradiction |
| `s_ret` | TF-IDF cosine, question ↔ evidence | Retriever-style similarity |
| `s_lex` | ROUGE-L (LCS F-score) | ROUGE-L (LCS F-score) |
| Needs downloads? | **No** | Yes (`sentence-transformers`, `torch`, Hugging Face access) |
| Status | ✅ Run and reported | ⚠️ **Implemented but not yet run** |

**Design decisions**

| Choice | Why |
|---|---|
| Five low-dimensional, named features | Every prediction can be explained by looking at five numbers. |
| Classical classifiers (LR / RF) | Millisecond-scale inference; no GPU or LLM call needed at verification time. |
| Abstention via confidence thresholds | A verifier that can defer is more useful in deployment than one forced to guess. |
| `τ_low`, `τ_high` calibrated on a validation slice **of the training set only** | The test set never influences the thresholds. |
| TF-IDF vocabulary fitted on training examples only | Test vocabulary and IDF weights do not influence model training. |

---

## 📊 Results

All numbers are measured outputs of the **proxy-mode** run (`--mode proxy`, seed 42, **3,750 train / 1,250 test**, balanced 2,500 Supported + 2,500 Hallucinated pairs from HaluEval QA). Both answers from each sampled source row stay in the same split. Raw numbers live in [`results/results_proxy.json`](results/results_proxy.json) and [`results/results_proxy.yaml`](results/results_proxy.yaml).

### Baselines vs. fused classifiers

| Method                               | Ours Acc  | Paper Acc | Ours Macro-F1 |
|--------------------------------------|:---------:|:---------:|:-------------:|
| Lexical only                          | 0.7752    | 0.7536    | 0.7743        |
| Semantic-only                          | 0.5896    | 0.5672    | 0.5880        |
| Semantic + retrieval                    | 0.5912    | —         | 0.5907        |
| NLI-proxy only                           | 0.8400    | 0.8472    | 0.8388        |
| Fused — Logistic Regression               | 0.8768    | 0.8784    | 0.8768        |
| **Fused — Random Forest (LEVER-RAG)**      | **0.9472** | **0.9448** | **0.9472**    |

Fusing complementary signals clearly beats every single signal. `Semantic + retrieval` is this repo's reading of the paper's "Semantic+X" baseline (see [notes](#-known-differences--honest-notes)).

<p align="center">
  <img src="results/fig2_baselines_proxy.png" alt="Baseline comparison (proxy mode)" width="620">
</p>

### Ablation — what each feature contributes

Each row retrains the Random Forest with one feature removed.

| Removed feature | Accuracy | Δ Accuracy | Δ Macro-F1 |
|:---------------:|:--------:|:----------:|:----------:|
| *(none — full model)* | 0.9472 | — | — |
| `s_sem` | 0.9480 | +0.0008 | +0.0008 |
| **`s_ent`** | **0.7488** | **−0.1984** | **−0.1992** |
| `s_con` | 0.9432 | −0.0040 | −0.0040 |
| `s_ret` | 0.9472 | 0.0000 | 0.0000 |
| `s_lex` | 0.9280 | −0.0192 | −0.0193 |

**Random Forest Gini importance**

| Feature | `s_ent` | `s_lex` | `s_sem` | `s_ret` | `s_con` |
|---|:---:|:---:|:---:|:---:|:---:|
| Importance | **0.575** | 0.231 | 0.102 | 0.081 | 0.011 |

The entailment-style proxy dominates, with lexical support second. `s_ent` and `s_lex` are weakly correlated on training rows (ρ ≈ 0.030).

<p align="center">
  <img src="results/fig4_ablation_proxy.png" alt="Ablation study (proxy mode)" width="560">
</p>

### Abstention — trading coverage for accuracy

Abstain on the least-confident *b*% of examples and measure accuracy on what is retained (Logistic Regression confidence):

| Abstention budget | Retained | Accuracy on retained |
|:-----------------:|:--------:|:--------------------:|
| 0%  | 1,250 | 0.8768 |
| 10% | 1,125 | 0.9084 |
| 20% | 1,000 | 0.9320 |
| 30% | 875   | 0.9509 |
| 40% | 750   | 0.9707 |
| 50% | 625   | 0.9728 |

**Calibrated three-way rule** (`τ_low = 0.265`, `τ_high = 0.878`, fitted on a validation slice of the training set):

| Split | Coverage (committed) | Accuracy on committed |
|---|:---:|:---:|
| Validation (calibration) | 0.699 | 0.950 |
| **Test** | **0.712** | **0.954** |

<p align="center">
  <img src="results/fig3_selective_proxy.png" alt="Selective prediction curve (proxy mode)" width="620">
</p>

### Speed

Feature extraction in proxy mode runs at about **0.18 ms/example** on this machine (paper: ≈1.33 ms/example). These figures use different hardware and implementation paths, so they are **not comparable**.

---

## 🔬 Known Differences & Honest Notes

> [!NOTE]
> **Reproduction, not replication.** The paper does not fully specify the tokenizer, stopword and negation lists, Random Forest hyperparameters, Logistic Regression scaling, the sample seed/procedure, or what exactly "Semantic+X" means. This repository records its choices in [`configs/default.yaml`](configs/default.yaml), [`src/data.py`](src/data.py), and [`src/features.py`](src/features.py). Results are therefore an independent reproduction, not an exact recreation.

> [!WARNING]
> **Abstention curve still differs from the paper.** The corrected run rises through 50% abstention (0.973); the paper reports a dip from 40% to 50%. `scripts/verify.py` now prints side-by-side values and deltas instead of treating that shape as a software pass/fail test. The discrepancy remains an empirical difference, not a claimed fix.

> [!WARNING]
> **Full mode is untested.** `--mode full` (Sentence-BERT + DeBERTa NLI) is implemented, but the build sandbox could not reach Hugging Face, so it has **never been run**. Treat it as untested until you run it yourself.

- **Evaluation hygiene:** answer pairs from the same source item are kept together; TF-IDF and calibration feature fitting use training groups only. Regenerated results supersede the earlier random-pair split results.
- **Timing:** 0.18 ms/example here vs. ≈1.33 ms in the paper — different hardware and a vectorised TF-IDF path, so the two are not comparable.
- **Baselines:** `Semantic + retrieval` is this repo's interpretation of the paper's "Semantic+X" baseline.
- **Thresholds:** `τ_low` / `τ_high` (0.296 / 0.888 in this run) are calibrated on source-group-separated validation data from the training split because the paper gives no values.
- **Shared limits with the paper:** proxy features instead of pretrained models, gold evidence (no real retrieval step), and binary training labels (the *Uncertain* class is produced by abstention, not learned).

---

## 📁 Repository Structure

<details open>
<summary><b>Show project structure</b></summary>

```
.
├── src/
│   ├── data.py                # HaluEval QA → (question, evidence, answer) pairs
│   ├── features.py            # ProxyExtractor + FullExtractor, ROUGE-L, coverage, negation
│   ├── models.py              # baselines and LR / Random Forest classifiers
│   ├── abstention.py          # confidence, 3-way rule, selective curve, threshold calibration
│   └── experiment.py          # the full study: baselines, ablation, importance, abstention
├── scripts/
│   ├── run_experiment.py      # run the study (--mode proxy | full)
│   └── verify.py              # compare this run against the paper's reported numbers
├── tests/
│   └── test_lever_rag.py      # unit tests
├── configs/
│   └── default.yaml           # all seeds, splits, model and threshold settings
├── data/
│   └── qa_data.json           # HaluEval QA (jsonl)
├── results/                   # JSON / YAML results + figures from the proxy run
├── specs/                     # paper2code YAML intermediates (algorithm → plan)
├── docs/
│   ├── LEVER-RAG.pdf          # the paper
│   └── ...                    # STSD-2026 publication certificate
├── .github/workflows/tests.yml
├── requirements.txt
└── LICENSE
```

</details>

---

## ⚡ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Ayush-2703/LEVER_RAG.git
cd LEVER_RAG
```

### 2. Install

```bash
pip install -r requirements.txt
```

### 3. Reproduce the paper's run

```bash
# The run reported in the paper — classical feature proxies, no model downloads:
python scripts/run_experiment.py --mode proxy

# Compare local results with paper values and print per-value deltas:
python scripts/verify.py

# Run the test suite:
python -m pytest -q tests
```

The HaluEval QA data is already in `data/`. To re-download it:

```bash
curl -L -o data/qa_data.json https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json
```

### 4. (Optional) Full mode — the architecture the paper proposes

```bash
pip install sentence-transformers transformers torch   # xgboost optional
python scripts/run_experiment.py --mode full
```

Full mode swaps in Sentence-BERT cosine and an NLI cross-encoder (DeBERTa) for `s_sem` / `s_ent` / `s_con` / `s_ret`. It needs internet access to Hugging Face and, as noted above, **has not been run yet**.

---

## 🧪 Testing & CI

```bash
python -m pytest -q tests
```

The test suite checks the pieces that the results depend on:

| Test | What it verifies |
|---|---|
| `test_rouge_l_identity_and_disjoint` | ROUGE-L is 1 for identical text and 0 for disjoint text |
| `test_coverage_and_negation` | Coverage and negation-mismatch proxies behave as defined |
| `test_feature_shape_and_range` | Feature matrix has shape *(n, 5)* with values in range |
| `test_confidence_and_three_way` | Confidence formula and the Supported / Hallucinated / Uncertain rule |
| `test_selective_curve_monotone_when_confidence_informative` | Selective accuracy rises when confidence is informative |
| `test_threshold_calibration_respects_target` | Calibrated thresholds meet the target committed-accuracy |
| `test_dataset_construction` | Balanced Supported / Hallucinated pair construction |

Every push and pull request to `main` runs [`.github/workflows/tests.yml`](.github/workflows/tests.yml): it checks out the repo, sets up Python 3.11 with pip caching, installs `requirements.txt`, and runs `pytest`.

---

## ⚙️ Configuration

Everything that affects results is in [`configs/default.yaml`](configs/default.yaml):

| Section | Key settings |
|---|---|
| `data` | `n_items: 2500`, `seed: 42` (→ 5,000 pairs) |
| `split` | `test_size: 0.25`, `seed: 42` (→ 3,750 train / 1,250 test) |
| `random_forest` | `n_estimators: 300`, `random_state: 42` |
| `logistic_regression` | `max_iter: 1000` |
| `abstention` | budgets `0.0 … 0.5`; default `tau_low: 0.3`, `tau_high: 0.7` (replaced by calibrated values in the reported run) |
| `full_mode` | `all-MiniLM-L6-v2` (Sentence-BERT), `nli-deberta-v3-base` (NLI) |

---

## 🧭 Limitations & Future Work

- Reported results use **proxy features**; the pretrained-model architecture is implemented but still needs to be run and evaluated.
- Evidence is the **gold evidence** from HaluEval — there is no real retrieval step, so retrieval failures are not exercised.
- Training labels are **binary**; the *Uncertain* outcome comes purely from confidence thresholding.
- Evaluation covers **one dataset** (HaluEval QA); generalisation to other RAG benchmarks is untested.
- The abstention-curve discrepancy with the paper remains **unresolved**; the source paper does not give enough implementation detail to force matching values responsibly.
- Natural next steps: run `--mode full`, add an end-to-end retrieve → generate → verify demo, and explore gradient-boosted classifiers (`xgboost` is already listed as an optional dependency).

---

## 📜 Citing

If this implementation is useful for your work, please cite the paper:

```bibtex
@inproceedings{singh2026leverrag,
  title     = {LEVER-RAG: Light-Weight Explainable Verification for RAG Hallucinations},
  author    = {Singh, Ayush Kumar and Srivastava, Garima},
  booktitle = {International Conference on Smart Technologies for Societal Development (STSD-2026)},
  address   = {Amity University Uttar Pradesh, Lucknow},
  year      = {2026}
}
```

---

## 📜 License

Source code in this repository is released under the **MIT License** — see [`LICENSE`](LICENSE).
The HaluEval dataset and the publication materials in `docs/` retain their respective terms and are **not** relicensed by this project license.

---

## 👤 Author

<div align="center">

### Ayush Kumar Singh

*Entry-level engineer in AI, ML, DL, GenAI, LLM, NLP, Adversarial ML, Geospatial AI Systems*<br>
Building practical ML systems with careful evaluation and clear, reproducible engineering.

[![GitHub](https://img.shields.io/badge/GitHub-Ayush%20Kumar%20Singh-181717?style=for-the-badge&logo=github)](https://github.com/Ayush-2703)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Ayush%20Kumar%20Singh-0A66C2?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/ayushsingh2703)
[![Email](https://img.shields.io/badge/Email-Ayush%20Kumar%20Singh-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:ab49ayush@gmail.com)

</div>

---

<div align="center">

**If this repository helped you, please consider giving it a ⭐**  
*It takes 2 seconds and helps others discover it.*

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:020617,50:1E3A8A,100:5B21B6&height=100&section=footer" width="100%"/>

</div>
