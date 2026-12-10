# Spec 03 — Authorized hybrid retrieval and reranking

**Depends on** [Spec 02 — Offline ingestion and hybrid search index](02-offline-ingestion-and-hybrid-index.md).

**Deliverable.** A Python retrieval service that takes a question and a server-resolved caller team and returns up to five ranked, citable sections. It also supports exact section lookup and source listing for the future MCP tools. Demonstrate the service against the existing PostgreSQL index without running a chat model. API-key resolution, HTTP endpoints, MCP transport, LangGraph, query rewriting and answer generation belong to later specs.

## 1. Fit the current repository

| Location | Change |
|---|---|
| `retrieval/service.py` | Define the public Python methods, typed evidence and source summaries. Coordinate query embedding, snapshot reads and reranking. |
| `retrieval/store.py` | Reuse keyword search, vector search and reciprocal rank fusion. Add authorized candidate hydration, exact section lookup and current source listing. Reuse existing connections and schema conventions. |
| `providers.py` | Add query embedding to the existing Ollama adapter or reuse its underlying batch transport. Apply the query prefix exactly once. |
| `retrieval/ranking.py` | Batch-score query/section pairs using the local reranker. Keep scoring separate from SQL and reuse the existing RRF implementation. |
| `security.py` | Reuse the team mapping. If the old Finance fallback exists, correct it here and add a regression test. |
| `src/knowledge_assistant/evaluation/`, `tests/`, `docs/` | Provide a retrieval-only runner, automated tests, measured results, and setup instructions. Grading YAML lives in `evaluation/test_criteria/`. |

Use the three Spec 02 tables as published. This feature needs no schema migration or re-ingestion. Inspect the checkout first: smoke helpers and some fixes may already exist. Keep the ingestion CLI and its tests working.

## 2. Public service contract

| Operation | Input and result |
|---|---|
| `await service.search(caller, question, *, limit=5)` | Ordered list of evidence. Trim the question, require 1–2,000 characters and an integer limit of 1–5. Validate before model or DB work. Return an empty list when there are no authorized candidates. |
| `await service.get_section(caller, doc_id, section_id)` | One evidence record or `None`. Missing and inaccessible IDs follow the same scoped query and produce the same result. |
| `await service.list_sources(caller)` | Current authorized sources, unique by doc_id and ordered by title then doc_id. Return doc_id, title, version and source_date. |

Evidence fields: `doc_id`, `section_id`, `title`, `version`, `source_date`, `chapter_heading`, `section_heading`, and sanitized `body`. Use actual persisted values. Preserve the exact source wording, tables and numbered headings. Keep vectors, SQL ranks, reranker scores, and model diagnostics internal. Each section appears at most once; multiple sections from the same document are valid.

The caller is trusted context supplied by the application after authentication. The evaluator may supply an explicit fixture team. Allow General → shared, HR → shared + HR, Finance → shared + Finance. Reject unknown callers before opening a cursor or calling a model. The word “HR” in a question has no effect on identity.

## 3. Search implementation

1. **Embed once.** Use the Spec 02 query formatter to embed `search_query: <trimmed question>` with Ollama. Validate one finite, nonzero vector of the expected dimension. Use the same embedding model, installed digest, and dimension as the active index. Resolve model identity from the configured provider and compare with index metadata before scoring. Treat an absent or incompatible index as an operational error. Keep network I/O outside the database transaction.
2. **Read one published build.** Use a short read-only REPEATABLE READ transaction for metadata, both candidate lists, and section hydration, or use one statement that provides the same snapshot guarantee. Default READ COMMITTED across several SELECTs permits publication between reads. If the adapter does synchronous DB I/O, run the whole blocking read on one worker with one connection or use an async driver consistently. Release the connection before reranking.
3. **Run both scoped searches for the same question.** Each SQL branch joins sections to documents and filters by allowed team before its LIMIT. Keyword: match `websearch_to_tsquery('english', question)`, sort by descending `ts_rank_cd`. Semantic: sort by ascending pgvector cosine distance using the query embedding. Take up to 20 per branch. Use parameterized SQL and break ties by doc_id then section_id. An empty keyword branch is valid.
4. **Fuse ranks.** Use one-based ranks. For each composite section key, sum `1.0 / (60 + rank)` across branches that contain it. Keep branch-only candidates. Sort by descending fused score, then doc_id and section_id. Up to 40 unique candidates are possible. Hydrate these authorized candidates in one bounded query, retaining their fused rank. Per-document round trips are unnecessary.
5. **Rerank for relevance.** Proposed assessment default: a local cross-encoder, `cross-encoder/ms-marco-MiniLM-L-6-v2`. Provision it once, pin and document the model revision used in evaluation, and load one instance per application process. Score pairs consisting of the original trimmed question and the candidate title, heading path and body. Batch candidates in fused order. Use the model tokenizer's supported maximum length, preserve the query, and truncate only the scoring copy of the passage. Return the full persisted body. Sort by descending reranker score, then fused rank, then composite key. Unit tests inject a deterministic scorer. Document CPU setup, dependency locking and model cache location; keep health and ingestion independent from reranker startup.
6. **Return evidence.** Take the requested limit. A high rank measures relative relevance; it does not establish answer sufficiency. A handbook reference to a policy may be legitimate evidence for the policy's existence while giving no evidence for its detailed provisions. The later graph handles sufficiency and the public refusal. Operational failures from the DB, embedder, or reranker must surface as service errors without query text, document content, keys, or upstream bodies. Propagate cancellation. Skip later stages after a request is cancelled.

## 4. Exact lookup and listing

Use the same server-side team predicate for both operations. Exact lookup must match `doc_id` and `section_id` together in an authorized join; avoid a preliminary unrestricted existence query. Source listing reads document metadata directly. Neither operation needs an embedding or reranker. Test these independently so MCP can later call the same functions directly.

## 5. Evaluation and operator checks

Provide a retrieval-only CLI runnable with the existing Compose database and configured models. Document two copyable invocations in docs/README.md: one single-question example with a fixture team, and one full assessment run. The team argument belongs to this local evaluator only. The runner should read the supplied answer key outside the application package. A model must never receive expected answers or expected section IDs.

For Q1–35 record the key, expected section IDs or accepted alternatives, top-five IDs after RRF, and top-five IDs after reranking. Report Hit@5 before and after reranking (any accepted evidence present). For questions requiring multiple facts, also report complete evidence coverage (every required evidence group represented). For example, Q7 requires Approval Limits and Vendor Quotes; Q26 requires handbook 21.2 and 21.3. Accept the documented alternative sources where applicable. Record corpus build ID, embedding tag/digest, reranker revision and candidate limits. Publish aggregate metrics and failed question IDs in docs/EVALUATION.md. Label fixture and live-model measurements separately. Avoid reporting retrieval hits as answer accuracy.

## 6. Acceptance tests for Cursor

| ID | Verification |
|---|---|
| RET-01 | Reject invalid team, blank/oversized question, and invalid limit before external work. Test explicit HR, Finance and General mappings. |
| RET-02 | Spy on embedding input: exactly one query embedding, correct prefix, no document prefix. Test digest or dimension mismatch, zero vector and missing index as operational errors. |
| RET-03 | With PostgreSQL and pgvector, demonstrate keyword-only and vector-only candidates, including a query with an empty keyword branch. For a natural-language hybrid probe both branches must use the same question. |
| RET-04 | Use an unauthorized exact keyword match and an unauthorized nearest vector. Assert exclusion from both candidate lists, all reranker inputs and final evidence. Run with General, HR and Finance. |
| RET-05 | Given fixed branch ranks, assert the RRF score arithmetic, composite-key deduplication, branch-only retention, and deterministic ties. |
| RET-06 | Use a fake scorer to promote a candidate below fused rank five into the final five. Verify one batch interface, stable ordering on ties, correct requested limit, and untruncated section bodies. Provider failure must not look like an empty result. |
| RET-07 | Confirm list counts of 5/8/8 and current Leave Policy v2. Fetch an allowed exact section; verify a missing and a restricted lookup return identical service results. Confirm these calls make zero model requests. |
| RET-08 | Search the facilities question as General. Returned evidence may contain the badge-reader schedule; the removed assistant-directed paragraph must never reach the reranker or the caller. |
| RET-09 | Publish a replacement during a retrieval integration test. Demonstrate that metadata, selected IDs and hydrated bodies belong to one build. Use a disposable test DB. |
| RET-10 | Run the 35 answerable cases with real Ollama, PostgreSQL and the selected reranker. Report measured RRF and reranked results, including multi-section misses. Investigate regressions without encoding fixture answers in retrieval logic. |

Run the existing Spec 01–02 suite alongside these tests. Report commands, passed/failed/skipped counts, and reasons for skipped live checks. Submission evidence for this milestone is a working Python service and a reproducible retrieval report.
