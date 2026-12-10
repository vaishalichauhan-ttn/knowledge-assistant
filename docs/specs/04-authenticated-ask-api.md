# Spec 04 — Authenticated JSON API

**Goal:** Implement the HTTP contract for asking an employee policy question. Use the caller type and evidence fields from [Spec 03](03-hybrid-retrieval-and-reranking.md). Spec 05 introduces audit logging. Later milestones connect LangGraph, expose MCP tools, add streaming, and score real responses.

## 1. Endpoint and input

| Property | Contract |
|---|---|
| Endpoint | `POST /ask` |
| Headers | `Authorization: Bearer <api-key>` and `Content-Type: application/json` |
| Body | A JSON object with one required string field, `question`. Trim surrounding whitespace and accept 1–2,000 characters after trimming. Reject extra fields, including `team` and `caller`. |
| Output | `application/json` |

```json
{"question":"How many days of annual leave do full-time employees get?"}
```

## 2. Authentication and dispatch

1. Authenticate before body validation. The shared resolver in `auth/keys.py` maps an active bearer key to exactly one caller team: `general`, `hr`, or `finance`. Missing, malformed, unknown, and revoked keys receive the same 401 response.
2. Reuse the existing key registry if available. Otherwise configure one environment variable per team (`API_KEY_GENERAL`, `API_KEY_HR`, `API_KEY_FINANCE`) with the plaintext bearer secret; optional `API_KEY_<TEAM>_REVOKED=true` marks a key inactive without removing it. Validate configuration on load (including duplicate secrets across teams). An empty registry denies all protected requests. Document local key setup and reload after revocation.
3. Pass the trusted caller and trimmed question once to an injected async handler: `answer(caller, question) -> AnswerResult`. A Finance key stays Finance even when the question says “I am from HR.”
4. Use deterministic handlers in contract tests. Until the real answer workflow is wired, a valid authenticated request in the running app returns the 503 response below. Keep `GET /health` public.

## 3. Expected responses

**200 — Answer supported by authorized evidence.** Return a nonblank answer and one or more citations. Each citation uses the source fields shown below. Preserve multiple citations when required. Omit section bodies, scores, and vectors.

```json
{
  "answer": "Full-time employees receive 24 days of paid annual leave per calendar year.",
  "citations": [
    {
      "doc_id": "hr-leave-policy",
      "section_id": "annual-leave",
      "title": "Leave Policy",
      "version": "2.0",
      "source_date": "2026-01-15",
      "chapter_heading": "Annual Leave",
      "section_heading": "Annual Leave"
    }
  ]
}
```

**200 — Employee Handbook citation.** For “How many days can I work from another country, and how early must I ask?”, return the parent chapter and the exact numbered subsection. Copy both headings and IDs from Spec 03 evidence.

```json
{
  "answer": "You can work from another country for up to 20 working days per calendar year. Submit your request through the HR portal at least 30 days in advance and get People team approval before travelling.",
  "citations": [
    {
      "doc_id": "all-employee-handbook",
      "section_id": "5-3-working-from-another-location",
      "title": "Employee Handbook 2026",
      "version": "4.0",
      "source_date": "2026-01-10",
      "chapter_heading": "5. Remote and Hybrid Working",
      "section_heading": "5.3 Working from Another Location"
    }
  ]
}
```

When two subsections support different facts, return one citation per distinct `(doc_id, section_id)`. For an answer covering the international relocation allowance and its repayment conditions, return both §21.2 Relocation Package and §21.3 Repayment, preserving the shared chapter heading on each.

**200 — Insufficient authorized evidence.** Use this exact response for both missing information and information outside the caller’s permissions.

```json
{"answer":"I don't know.","citations":[]}
```

| Status | Condition | Exact response body |
|---|---|---|
| 401 | Invalid or missing authentication, including when the body is malformed | `{"error":"Unauthorized"}` |
| 422 | Authenticated request with malformed JSON, missing or invalid question, or extra fields | `{"error":"Invalid question"}` |
| 503 | Answer handler unavailable, unconfigured, timed out, or returned an invalid result | `{"error":"Knowledge service unavailable"}` |

Include `WWW-Authenticate: Bearer` on 401. Keep credentials, request bodies, restricted document identifiers, and exception details out of error responses.

## 4. Implementation locations

| Location | Instruction |
|---|---|
| `api/routes.py` | Keep all REST routes in the shared router. Define typed input/output schemas and document bearer auth, payloads, and statuses in OpenAPI. |
| `auth/keys.py`, `auth/policy.py` | Keep credential resolution independent of FastAPI so MCP can use it later. Migrate the caller types and team policy from `security.py`, update imports, and retire the old module. |
| `main.py`, `config.py` | Wire the key resolver and answer dependency in the app factory. Preserve existing retrieval and ingestion entry points. |
| `docs/README.md` | Document local key setup, a curl example, and the expected 503 before LangGraph is connected. Update the architecture diagram for the shared auth package. |

## 5. Acceptance tests

| ID | Check | Expected result |
|---|---|---|
| API-01 | Public health route and generated OpenAPI | Health returns 200. OpenAPI describes the secured ask endpoint and its response schemas. |
| API-02 | Missing, malformed, unknown, and revoked keys, including a malformed body with no key | Identical 401 body and challenge. Zero handler calls. |
| API-03 | HR, Finance, and General keys; Finance question claiming HR identity | Handler receives the team from the key and the trimmed question exactly once. |
| API-04 | Blank, non-string, missing, oversized, malformed JSON, or extra field; lengths 1 and 2,000 | Invalid requests receive 422 before dispatch. Both boundary lengths are accepted. |
| API-05 | Inject a successful handler, a handler returning two citations, and one abstaining | Assert actual JSON against the contracts above, including both citations and the exact refusal. |
| API-06 | Omit the handler, simulate timeout or dependency failure, and return malformed output | Each returns the standard 503. |
| API-07 | Exercise the real resolver and Spec 03 retrieval through a test handler in a disposable database | HR can retrieve Band Structure. The same question with a General key yields only shared candidates. Concurrent calls retain their own callers. |
| API-08 | Inject handbook evidence for §5.3, then a relocation result supported by §21.2 and §21.3. | Assert exact numbered chapter and subsection headings and IDs in the HTTP response. The relocation case returns two distinct section IDs under the same document and chapter. |

Run the existing regression suite and report passed, failed, and skipped checks. These tests verify the HTTP contract. The later evaluation runner records actual API and MCP responses for assessment scoring.
