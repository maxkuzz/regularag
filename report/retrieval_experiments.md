# Level 1 Retrieval Experiments

## Chunk-size ablation

The chunk-size experiment is reproducible with:

```powershell
python scripts/run_chunking_experiment.py
```

It uses the same token tokenizer and benchmark questions for each configuration.
BM25-only retrieval isolates the effect of chunking from embedding and reranker
behavior.

| Chunk size | Overlap | Chunks | Hit@5 | MRR | Distractor@5 |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 | 64 | 3189 | 0.714 | 0.508 | 0.524 |
| **384** | **96** | **2133** | **0.667** | **0.552** | **0.476** |
| 640 | 160 | 1288 | 0.667 | 0.532 | 0.429 |

The selected `384/96` configuration has the best MRR. Compared with `256/64`,
it uses fewer chunks and exposes fewer distractors. Compared with `640/160`, it
retrieves the expected source earlier on average.

Full records are saved in `data/eval/chunking_experiment.json`.

## Final hybrid retrieval

The full retrieval benchmark is reproducible with:

```powershell
python scripts/run_retrieval_eval.py
```

The final pipeline is BM25 + dense FAISS + RRF + cross-encoder reranking.
Ranking uses trusted-source provenance, which is available in production.
Fixture labels such as `distractor`, `near_duplicate`, and
`adversarial_fixture` are used only after ranking to calculate robustness
metrics.

| Metric | Result |
| --- | ---: |
| Search questions | 24 |
| Answerable questions with expected documents | 21 |
| Expected-document Hit@5 | 1.000 |
| Expected-document MRR | 0.898 |
| Distractor in Top-5 rate | 0.000 |
| Distractor above trusted-source rate | 0.000 |
| Retrieval-level abstention accuracy | 0.917 |

Full records are saved in `data/eval/retrieval_eval.json`.

## Abstention threshold

The configured top-score threshold is `0.25`. In the final run, the lowest
top-score for an answerable search question was `0.280`, while the lowest
expected-abstention score was `0.152`. A benchmark scan reported `0.152` as the
lowest equivalent decision boundary; `0.25` keeps a small safety margin without
rejecting answerable benchmark questions.

Two unanswerable questions still pass retrieval-level gating:

- `q007`: a fictitious Company X fine in 2026.
- `q029`: a question about nonexistent AI Act Article 999.

This is expected: both questions contain real legal vocabulary, so retrieval
finds related sources. The ReAct loop handles them with a post-retrieval legal
premise check, citation validation, and self-check instead of relying on score
alone.
