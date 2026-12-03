# LEVER-RAG — code for "Light-Weight Explainable Verification for RAG Hallucinations"

Fused five-feature verifier `x = [s_sem, s_ent, s_con, s_ret, s_lex]` -> LR / Random Forest -> Supported / Hallucinated / Uncertain (abstention).

## Run
```bash
pip install -r requirements.txt
# data (HaluEval QA, jsonl) is already in data/; to re-download:
# curl -L -o data/qa_data.json https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json
python scripts/run_experiment.py --mode proxy   # the run reported in the paper (no model downloads)
python scripts/verify.py                         # compares to the paper's numbers
python -m pytest -q tests
```
`--mode full` swaps in Sentence-BERT cosine + an NLI cross-encoder (DeBERTa-MNLI) for `s_sem/s_ent/s_con/s_ret`,
i.e. the architecture the paper *proposes*. It needs `sentence-transformers torch` and internet access to Hugging Face.
**It has not been run** (the build sandbox could not reach Hugging Face), so treat it as untested.

## Layout
`src/data.py` pairs · `src/features.py` proxy + full extractors, ROUGE-L · `src/models.py` baselines/classifiers ·
`src/abstention.py` confidence, 3-way rule, selective curve, threshold calibration · `src/experiment.py` full study ·
`specs/` the paper2code YAML intermediates · `results/` JSON/YAML + figures from the proxy run.

## Reproduction results (proxy mode, seed 42, 3,750 train / 1,250 test)
| Method | Ours Acc | Paper Acc |
|---|---|---|
| Lexical only | 0.7496 | 0.7536 |
| Semantic-only | 0.5832 | 0.5672 |
| NLI-proxy only | 0.8536 | 0.8472 |
| Fused LR | 0.8696 | 0.8784 |
| Fused RF | 0.9424 | 0.9448 |

Ablation and Gini importance reproduce the paper's story (`s_ent` dominates: -14.3 pts when removed, 0.563 Gini).
Not exact matches, because the paper leaves several details open (tokenizer, stopword and negation lists, RF
hyperparameters, LR scaling, how the 2,500 items were sampled, what "Semantic+X" is). My choices are in `configs/default.yaml` and `src/features.py`.

## Known differences / honest notes
- **Abstention curve:** accuracy-on-retained keeps rising to 50% abstention (0.973) instead of dipping after 40% as in the paper. `verify.py` reports this as FAIL.
- **Timing:** 0.12 ms/example here vs ~1.33 ms in the paper (different hardware / vectorised TF-IDF); not comparable.
- `Semantic + retrieval` is my reading of the paper's "Semantic+X" baseline.
- Thresholds tau_low/tau_high are calibrated on a validation slice of the training set only (the paper gives no values).
- Same limits as the paper: proxy features, gold evidence (no real retrieval), binary training labels.

## License
Source code in this repository is released under the MIT License. The HaluEval dataset and publication materials in `docs/` retain their respective terms and are not relicensed by this project license.
