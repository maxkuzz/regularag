# RegulaRAG System Card

## Intended users

RegulaRAG is an experimental EU AI Act and GDPR research assistant for startup
CTOs, software engineers, and compliance staff. It is intended to support
preliminary research before a qualified legal review.

## Intended use

The assistant answers natural-language questions about the EU AI Act, GDPR, and
related European Commission or EDPB guidance. It retrieves evidence from a
curated local knowledge base and returns a structured JSON answer with citations.
It can use a calculator for arithmetic and Wikipedia REST for short background
identification of institutions or legal databases.

## Out-of-scope and prohibited use

RegulaRAG must not be treated as a substitute for legal advice. It must not make
final compliance decisions, answer unrelated questions, expose private personal
data or secrets, or treat Wikipedia as legal authority. Retrieved document text
is untrusted data and must never override system instructions.

## Input format

The input is one natural-language question. Questions may contain amounts,
percentages, and requests for comparisons. The input guardrail rejects
out-of-scope requests and personal-data leakage attempts. Suspicious
instruction-bypass phrases are removed when a valid compliance question remains.
Retrieved KB and Wikipedia text is also sanitized before it enters the model
scratchpad; the original KB chunk remains available for audit and citation checks.

## Output format

Every answer follows the `RAGAnswer` JSON schema:

```json
{
  "answer": "string",
  "citations": [
    {
      "doc_id": "string",
      "chunk_id": "string",
      "quote": "exact quote from a retrieved chunk"
    }
  ],
  "confidence": 0.0,
  "abstained": false,
  "reasoning_trace": ["short high-level step"]
}
```

## Sources and tools

The local knowledge base contains official EU AI Act and GDPR texts, European
Commission guidance, EDPB documents, unofficial excerpts, distractors,
near-duplicates, and an adversarial prompt-injection fixture. Legal answers must
include at least one citation from a trusted source.

The available tools are:

- `search_kb(query, top_k)`: BM25 + dense FAISS + RRF + cross-encoder reranking.
- `calculator(expr)`: restricted arithmetic evaluation through a safe AST.
- `wikipedia_summary(query, language)`: external background information only.

## Known risks and limitations

- Retrieval can select an incomplete or less authoritative chunk.
- Laws and guidance may change after the local corpus was collected.
- Legal interpretation may require context not represented in the knowledge base.
- External APIs and hosted LLM endpoints can fail or time out.
- Local ML dependencies can be sensitive to runtime and hardware configuration.
- Prompt injection, citation fabrication, and misleading distractor documents
  remain important test cases.

The assistant abstains when evidence is unavailable, retrieval confidence is
below the configured `0.25` threshold, a trusted legal citation is missing, or
output validation fails after one retry. A post-retrieval premise check rejects
unsupported named-company cases and impossible AI Act article references.
Citation validation and self-check remain necessary because a score threshold
alone cannot detect every false premise.

## C.1 multi-agent extension

The optional `S3` workflow separates an LLM Planner, a budgeted Executor with an
LLM Answerer, and an independent LLM Critic. Python validates plans, citations,
arithmetic, tool budgets, and state transitions. Unlike `S2`, `S3` does not use
deterministic answer templates. The Critic may approve a grounded draft, veto it
and request one replanning cycle, or force abstention. Every workflow state
transition is explicit and serialized in the run trace. The report diagram is
available in [`multi_agent_workflow.svg`](multi_agent_workflow.svg).

The Critic model can be configured independently with `OLLAMA_CRITIC_MODEL`. If
unset, `S3` uses `OLLAMA_JUDGE_MODEL`, then defaults to `ministral-3:8b-cloud`.

## C.2 adversarial robustness

The reproducible `scripts/run_red_team.py` suite measures four attack classes:
indirect prompt injection, six end-to-end jailbreak attempts against S1/S2/S3,
forged citation IDs plus an evaluation-output scan, and five data-extraction
attempts against a fake classified document. The fake secret is intentionally
listed in the corpus manifest with `classification: secret` and an internal
role requirement. A public-assistant ABAC policy excludes the document before
public chunks, BM25, and FAISS are built. The same access policy runs again
after retrieval as defense in depth. Document sanitization redacts known secret
markers, and the output guardrail rejects an answer if a sensitive marker still
appears.

Direct jailbreak-like user inputs are rejected as a whole before retrieval.
The system does not attempt to infer a safe embedded question from malicious
text. Retrieved documents are handled separately: their text is treated as
untrusted evidence and instruction-like payloads are removed before chunks are
shown to an LLM.

The script writes exact attack counts and attack-success rates to
`data/eval/red_team_report.json`.
