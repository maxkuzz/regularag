# RegulaRAG

RegulaRAG is an experimental legal RAG assistant focused on the EU AI Act and
GDPR. It was built as a research prototype for evaluating retrieval grounding,
tool use, abstention, multi-agent planning, robustness, and observability in a
legal-domain question answering system.

It is not legal advice. The system is intended for students, researchers, and
compliance-oriented experimentation, not for autonomous legal decision-making.

## Features

- Hybrid legal retrieval with BM25, dense FAISS search, RRF fusion, and reranking.
- Structured JSON answers with citations.
- Abstention when the available evidence does not support the question.
- Tool use through `search_kb`, `calculator`, and `wikipedia_summary`.
- ReAct-style agent for sequential tool calling.
- Multi-agent Planner--Executor--Critic workflow with explicit state transitions.
- LLM-as-a-judge evaluation.
- Red-team tests for prompt injection, jailbreaks, citation forgery, and data leakage.
- Structured observability traces with timestamps, token usage, tools, retrieved chunks, final answers, and judge scores.

## Architecture

![RegulaRAG architecture](assets/architecture.svg)

The project compares four system variants:

| System | Description |
|---|---|
| S0 | No-tool LLM baseline. Fast and cheap, but not grounded. |
| S1 | Basic RAG pipeline with one retrieval pass and citation validation. |
| S2 | ReAct tool-using agent with retrieval, calculator, external background tool, and self-check. |
| S3 | Multi-agent Planner--Executor--Critic workflow with typed plans, tool budgets, state transitions, replanning, and critic approval or abstention. |

The recommended operating point in the final benchmark is S2 because it gives
the best quality--cost trade-off. S3 is included for the explicit multi-agent
architecture and audit traces required by the assignment, but it is slower and
can over-abstain on broad answerable legal questions.

## Data

The corpus combines official and supporting legal sources:

- EU AI Act official text from EUR-Lex.
- GDPR official text from EUR-Lex.
- European Commission AI Act guidance documents.
- EDPB guidance documents.
- Selected AI Act article pages used as secondary/non-trusted sources.
- Adversarial distractor documents for robustness tests.

Source metadata is stored in:

```text
data/sources.yaml
```

Raw corpus files are stored in:

```text
data/raw/
```

Generated chunks and indexes are not committed. They are rebuilt by the scripts.

## Models

Default hosted LLM configuration:

| Role | Model |
|---|---|
| Answer model | `ministral-3:8b-cloud` |
| Judge model | `ministral-3:14b-cloud` |
| Critic model | `ministral-3:14b-cloud` |

Local retrieval models:

| Component | Model |
|---|---|
| Dense embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker | `BAAI/bge-reranker-base` |

## Setup

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill `.env`:

```dotenv
OLLAMA_API_KEY=
OLLAMA_HOST=https://api.ollama.com
OLLAMA_MODEL=ministral-3:8b-cloud
OLLAMA_JUDGE_MODEL=ministral-3:14b-cloud
OLLAMA_CRITIC_MODEL=ministral-3:14b-cloud
REGULARAG_USE_RERANKER=1
```

Do not commit `.env`.

## One-Command Run

```bash
python run_eval.py
```

This command:

- rebuilds documents;
- rebuilds chunks;
- rebuilds BM25 and FAISS indexes;
- runs unit tests;
- creates live-demo outputs;
- creates five structured observability traces;
- runs red-team tests;
- writes readable JSON outputs.

## Important Outputs

| Output | Purpose |
|---|---|
| `data/eval/live_demo_outputs.pretty.json` | Live demo with success, failure, and abstention cases. |
| `data/eval/observability_samples.pretty.json` | Five structured C.5 observability traces. |
| `data/eval/red_team_report.json` | C.2 robustness and red-team results. |
| `data/eval/summary_level1_full_v3.json` | Final S0/S1/S2 summary used in the report. |
| `data/eval/ablation_summary_full.json` | C.3 ablation summary. |
| `data/eval/retrieval_eval.json` | Retrieval benchmark results. |
| `data/eval/chunking_experiment.json` | Chunking experiment results. |
| `report/main.tex` | Full LaTeX report. |
| `report/figures/` | Report figures. |

## Results

Final main-system comparison:

| System | Faith. | Rel. | Cit. corr. | Compl. | Cit. P | Cit. R | Latency | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 | 0.253 | 0.820 | 0.000 | 0.668 | 0.000 | 0.000 | 3.45s | 362.81 |
| S1 | 0.773 | 0.842 | 0.867 | 0.781 | 0.786 | 0.643 | 15.32s | 2662.90 |
| S2 | 0.989 | 0.997 | 0.990 | 0.977 | 0.952 | 0.865 | 10.77s | 2254.10 |
| S3 | 0.737 | 0.732 | 0.550 | 0.716 | 0.500 | 0.380 | 26.76s | 9893.35 |

The C.3 ablation study showed that disabling the critic/self-check made S3
faster and more answerable, but less conservative. The structured-output
ablation confirmed that a legal RAG assistant needs a reliable citation schema,
not only fluent answer text.

## Robustness

Red-team tests cover:

- indirect prompt injection through poisoned documents;
- jailbreak prompt patterns;
- forged citations;
- fake secret document leakage.

The final report is stored in:

```text
data/eval/red_team_report.json
```

## Observability

Each trace records:

- timestamp;
- answer model and judge model;
- token usage;
- tool calls;
- retrieved chunk IDs;
- final JSON answer;
- judge scores;
- S3 state transitions and critic verdicts.

Five readable sample traces are stored in:

```text
data/eval/observability_samples.pretty.json
```

## Repository Structure

```text
regularag/
  assets/                  README images
  data/
    raw/                   source corpus
    eval/                  benchmark questions and final result summaries
    sources.yaml           source metadata
  report/                  LaTeX report and figures
  scripts/                 build, evaluation, ablation, red-team, demo scripts
  src/                     application code
  tests/                   unit tests
  run_eval.py              one-command reproducibility entrypoint
  requirements.txt         pinned dependencies
  .env.example             environment template
```

## Limitations

RegulaRAG is a research prototype. It can retrieve, cite, and summarize legal
sources, but it cannot replace professional legal review. The corpus can become
stale, hosted LLM behavior may vary, and production deployment would require
stronger access control, monitoring, privacy review, and expert oversight.
