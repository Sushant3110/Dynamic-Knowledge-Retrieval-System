# Evaluation Report — Dynamic Knowledge Retrieval System (RAG)

## 1. Evaluation Setup

- **Evaluation mode:** `full`
- **Evaluation reference date:** `2026-12-11`
- **Execution timestamp (UTC):** `2026-12-11T18:18:25.106740+00:00`
- **Dataset size:** 30 questions across 4 logical documents, 12 document versions, and 16 indexed chunks
- **Embedding model:** `all-MiniLM-L6-v2` (`cpu`)
- **Gemini model:** `gemini-3.5-flash-lite`
- **Retrieval settings:** `TOP_K=5`, `DISTANCE_THRESHOLD=1.4` (baseline uses `min(2*TOP_K, MAX_TOP_K)` on comparison questions to match total context budget)

## 2. Retrieval Comparison (Traditional Baseline vs. Version-Aware RAG)

| Metric | Traditional Baseline | Version-Aware RAG |
|---|---|---|
| Evidence Recall@5 | 1.0000 (n=24) | 0.9583 (n=24) |
| Metadata Version Selection Accuracy | N/A (no version filter) | 96.4% (27/28) |
| Expected Version Retrieved | 100.0% (24/24) | 95.8% (23/24) |
| **Stale / Ineligible Retrieval Rate** | **100.0% (28/28)** | **0.0% (0/28)** |
| Future-Effective Leakage Rate | 71.4% (20/28) | 0.0% (0/28) |
| Version Selection Latency | N/A | mean 3.57 ms | median 2.69 ms | min 0.17 ms | max 11.52 ms |
| Retrieval Latency | mean 76.89 ms | median 75.81 ms | min 38.19 ms | max 174.72 ms | mean 75.6 ms | median 86.43 ms | min 0.0 ms | max 163.92 ms |

## 3. Answer-Generation Comparison

| Metric | Traditional Baseline | Version-Aware RAG |
|---|---|---|
| Completed Evaluations | 30 | 30 |
| **Answer Accuracy (Answerable)** | **95.8% (23/24)** | **95.8% (23/24)** |
| **Stale Answer Rate** | **0.0% (0/24)** | **0.0% (0/24)** |
| Citation Version Validity | 95.8% (23/24) | 100.0% (23/23) |
| Citation Evidence Support | 100.0% (23/23) | 100.0% (23/23) |
| Abstention Accuracy (Unsupported) | 100.0% (4/4) | 100.0% (4/4) |
| Temporal Clarification Accuracy | 0.0% (0/2) | 100.0% (2/2) |
| Unnecessary Abstention Rate | 3.3% (1/30) | 0.0% (0/30) |
| Generation Latency | mean 3893.24 ms | median 2499.26 ms | min 1375.45 ms | max 11882.58 ms | mean 3697.2 ms | median 2103.89 ms | min 0.0 ms | max 13538.42 ms |
| Total End-to-End Latency | mean 3952.96 ms | median 2579.31 ms | min 1407.13 ms | max 11960.64 ms | mean 3790.57 ms | median 2158.39 ms | min 0.52 ms | max 13736.3 ms |

## 4. Example Successes (Stale Retrieval Prevented)

- **Q001 (current):** *"How many paid leaves do employees currently receive?"* — Baseline retrieved ineligible/stale chunks (`versions=bd292774b34e4ab488c73190e65fab84;f1d5de7ba1eb4784a067d0aa9aa80bc0;911be8737c974701aa9428280b1c24cd;911be8737c974701aa9428280b1c24cd;1f1ce52cf7f144f5b3f6f0593577c97e`), whereas version-aware RAG pre-filtered strictly to `911be8737c974701aa9428280b1c24cd;7dbf1534127242e5bac9cd7bae676a3c;2b1f3b71d63a435ca0e06523a523a909;ecb19de05d4a49efb199db3c87c0f690`.
- **Q002 (current):** *"What is the present annual time-off carry-forward limit?"* — Baseline retrieved ineligible/stale chunks (`versions=911be8737c974701aa9428280b1c24cd;f1d5de7ba1eb4784a067d0aa9aa80bc0;bd292774b34e4ab488c73190e65fab84;1f1ce52cf7f144f5b3f6f0593577c97e;48647b6ce6b34eda81a35b0e1f88aac7`), whereas version-aware RAG pre-filtered strictly to `911be8737c974701aa9428280b1c24cd;7dbf1534127242e5bac9cd7bae676a3c;2b1f3b71d63a435ca0e06523a523a909;ecb19de05d4a49efb199db3c87c0f690`.
- **Q003 (current):** *"How many paid sick leave days are employees currently entitled to annually?"* — Baseline retrieved ineligible/stale chunks (`versions=911be8737c974701aa9428280b1c24cd;f1d5de7ba1eb4784a067d0aa9aa80bc0;bd292774b34e4ab488c73190e65fab84;1f1ce52cf7f144f5b3f6f0593577c97e;1f1ce52cf7f144f5b3f6f0593577c97e`), whereas version-aware RAG pre-filtered strictly to `911be8737c974701aa9428280b1c24cd;7dbf1534127242e5bac9cd7bae676a3c;2b1f3b71d63a435ca0e06523a523a909;ecb19de05d4a49efb199db3c87c0f690`.
- **Q004 (current):** *"What is the latest daily meal reimbursement limit for business travel?"* — Baseline retrieved ineligible/stale chunks (`versions=86152e75d60a4ab4a5b55cd5af541238;7dbf1534127242e5bac9cd7bae676a3c;48647b6ce6b34eda81a35b0e1f88aac7;7dbf1534127242e5bac9cd7bae676a3c;92cb1640bc0c4aa1bd1eb033c17ae4d8`), whereas version-aware RAG pre-filtered strictly to `911be8737c974701aa9428280b1c24cd;7dbf1534127242e5bac9cd7bae676a3c;2b1f3b71d63a435ca0e06523a523a909;ecb19de05d4a49efb199db3c87c0f690`.

## 5. Observed Failures, Clarifications, and Edge Cases

- **Missed retrieval evidence (Q013):** Recall@K = 0.0 on *"How many annual paid leaves did employees receive during 2025?"*  (version selection returned clarification/empty because another KB document had multiple 2025 revisions).
- **Version-aware answer/citation issue (Q013):** status=`clarification_required`, answer_correct=`False`, citation_valid=``, answer=`Multiple versions of 'remote_work_policy_2024' apply during 2025 (effective dates: 2025-01-01, 2025-07-01). Please specify an exact date (YY`
- **Expected temporal clarification (Q027):** *"What was the remote work policy in 2025?"* correctly triggers clarification rather than guessing.
- **Expected temporal clarification (Q028):** *"What was the leave policy before the previous update?"* correctly triggers clarification rather than guessing.

## 6. Interpretation & Limitations

- SQLite effective-date selection and pre-retrieval ChromaDB `version_id` filtering isolate current, historical, and scheduled future versions before similarity ranking.
- **Limitations:** Small synthetic dataset (4 logical documents, 12 versions, 30 questions); rule-based temporal parser does not cover arbitrary phrasing; deterministic answer scoring relies on contextual numeric/fact checks and does not substitute for full human semantic judgment; results depend on accurate user-supplied `effective_from` dates; external non-uploaded policy changes cannot be detected.
