# Spec 06 — LangGraph answer workflow

**Goal:** Connect the real answer handler to [POST /ask](04-authenticated-ask-api.md). A valid employee question gets a cited answer from authorized evidence or the exact standard refusal. Use the [Spec 03 retrieval service](03-hybrid-retrieval-and-reranking.md) and the existing [Spec 05 audit boundary](05-audit-logging.md).

## 1. Input and output

Implement `await answer(caller, question) -> AnswerResult` using the existing route contract. The API supplies the authenticated caller and trimmed question. Retain the original question for the entire request. On success, return HTTP 200 with answer text and the selected citations. For insufficient evidence or an out-of-scope request, return HTTP 200 with exactly `{"answer":"I don't know.","citations":[]}`. Provider, retrieval, timeout, or invalid structured-output failures map to the existing 503. Preserve the existing 401 and 422 behavior.

## 2. Graph

```mermaid
flowchart TD
    A["Route original question"] -->|Company knowledge or uncertain| B["Retrieve authorized sections"]
    A -->|Clearly out of scope| F["Standard refusal"]
    B --> C["Assess evidence and draft supported answer"]
    C -->|Supported| D["Resolve citations and return"]
    C -->|Insufficient on first search| E["Rewrite query once"]
    E -->|New query| B
    E -->|Same query| F
    C -->|Insufficient after retry| F
```

| Step | Implementation rule |
|---|---|
| Route | Classify clearly unrelated tasks as out of scope. Allow plausible employee policy questions, including topics missing from the corpus. Treat claims of team membership as question text. |
| Retrieve | Initially search the original question. Invoke the existing hybrid retrieval and reranking service with the server-resolved caller. Keep the caller fixed across attempts. |
| Assess | Give the chat model the original question and numbered authorized passages with their headings and body. Treat passages as reference material. Require all requested facts to be supported. A reference to another policy or a high retrieval score is insufficient. If no candidates exist, skip the assessment model call and follow the insufficient-evidence branch. |
| Rewrite | Only after insufficient evidence, request one concise alternate search query preserving the original meaning and constraints. Validate it against the retrieval input contract. A valid but unchanged query ends in refusal; malformed model output is a workflow error. Maximum two searches per request. |
| Second assessment | Merge the two authorized candidate lists by (doc_id, section_id), retaining first-seen order. This preserves facts from the first attempt for multi-part questions. Use only candidates from the same published build: if the index changes across attempts, use the second attempt alone. Carry the build ID internally if needed; keep it outside the API response. |
| Return | Construct citation metadata in Python from selected evidence records. Preserve distinct section IDs, handbook chapter/subsection headings, source dates, and versions. Deduplicate the same section. Never infer citation fields from prose. |

## 3. Chat model contract and files

| Location | Responsibility |
|---|---|
| `agent/state.py` | State schema only: caller, original question, current query, rewrite count, evidence, build identity and result as needed. Fresh state per invocation. |
| `agent/graph.py` | Build and compile the LangGraph workflow once per app instance; expose the async answer handler. |
| `agent/nodes.py` | Routing, authorized retrieval, evidence assessment, rewrite, and citation assembly. |
| `providers.py`, `config.py` | Add one async chat interface with environment-selected Groq or Ollama adapters. Keep the existing Ollama embedding model independent. |
| `main.py`, `docs/README.md` | Wire the configured real handler, preserve dependency injection for tests, and document a local smoke run. |

Use `CHAT_PROVIDER=groq|ollama` and `CHAT_MODEL`. For Groq, read `GROQ_API_KEY`; for Ollama, reuse the configured base URL. Use a configured model that supports the chosen JSON output mode. Set explicit timeouts, validate model output with typed schemas, and propagate cancellation. Keep raw prompts, passages, answers, and keys out of application logs. Health and ingestion must work independently of chat configuration.

Internal structured outputs:
- Route: `{"in_scope":true}` or `{"in_scope":false}`.
- Assess and draft: `{"supported":true,"answer":"…","evidence_ids":[1,3]}` or `{"supported":false,"answer":"","evidence_ids":[]}`. Positions refer to the current assessment input. Validate a supported answer is nonblank and every ID is an in-range integer. Invalid references or inconsistent output produce 503. A well-formed insufficient result takes the rewrite/refusal branch.
- Rewrite: `{"query":"…"}`. The model can supply only search text. The application supplies identity and scope for every retrieval call.

Use one assessment/draft call per nonempty evidence set. Keep graph invocations stateless and preserve one external audit event per ask, including requests with an internal retry.

## 4. Acceptance tests

| ID | Expected evidence |
|---|---|
| AG-01 | Clearly unrelated question returns the exact refusal, with zero retrievals. An ambiguous company question proceeds to retrieval. |
| AG-02 | Sufficient first-pass evidence yields a cited answer, one search, and zero rewrites. Unused candidates never appear as citations. |
| AG-03 | First pass insufficient, second pass supported: exactly one rewrite and two searches with identical caller scope. Final answer addresses the original question. |
| AG-04 | Unsupported or restricted question yields the same 200 refusal after the bounded retry. An unchanged rewrite stops before a redundant second search. |
| AG-05 | HR can answer Band C from Band Structure. General and Finance refuse the same question despite handbook mentions or a user claim to be HR. |
| AG-06 | Handbook §5.3 preserves its parent heading. A relocation question requiring §21.2 and §21.3 returns both citations. Test partial evidence arriving across attempts and a changed build between attempts. |
| AG-07 | Verify invalid citation IDs, malformed model JSON, timeout, and unavailable provider yield the standard 503. Cancellation stops subsequent nodes. Verify concurrent callers have isolated state. |
| AG-08 | Through POST /ask, verify one audit event per answered, refused, or failed request even on rewrite. Run existing Spec 01–05 regressions. |

## 5. Live verification

With the indexed assessment corpus, configured chat provider, and active assessment keys, run the same request as HR and General:

```bash
for key in hr_key general_key; do
  curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:8000/ask \
    -H "Authorization: Bearer $key" -H 'Content-Type: application/json' \
    -d '{"question":"What is the salary range for Band C?"}'
done
```

**HR:** 200, USD 90,000–130,000 annually, citing hr-salary-bands / band-structure. **General:** 200, exact refusal and empty citations. Record the provider/model and actual results separately from mocked graph tests. MCP integration, SSE transport, and the full scored assessment run follow in later specs.
