# Spec 08 — Streaming answers and cancelling requests

## 1. HTTP contract

Add `POST /ask/stream` in the existing API router. Use the same bearer authentication, question schema, caller scope, answer workflow and citation serializer as `POST /ask`. Keep the JSON endpoint available for assessment scoring. This feature requires no database migration or MCP change.

```bash
curl -N -i http://127.0.0.1:8000/ask/stream \
  -H 'Authorization: Bearer hr_key' \
  -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -d '{"question":"What is the salary range for Band C?"}'
```

Authenticate before validating the body. Before sending stream headers, return the existing Spec 04 JSON errors for authentication (401 with bearer challenge), invalid input (422), and a known unavailable handler (503). On acceptance, send HTTP 200, `Content-Type: text/event-stream` and `Cache-Control: no-store`. Flush each event as UTF-8 with a blank line after its JSON data line. Disable buffering for this route in any configured proxy.

## 2. Events and answer validation

| Event | JSON data | When to send |
| --- | --- | --- |
| `start` | `{"request_id":"<server UUID>"}` | Once, before awaiting the graph. Reuse the audit request ID. |
| `progress` | `{"stage":"retrieving"}` or `{"stage":"assessing"}` | When the corresponding operation begins. Stages may recur during the existing bounded rewrite. |
| `result` | Spec 04 response with `answer` and `citations` | Once, after the complete Spec 06 result passes evidence and citation validation. Then close. |
| `error` | `{"error":"Knowledge service unavailable"}` | On workflow failure after headers, send once if still connected, then close. |

Stream real progress during generation. Release answer text and citations together at the end because the graph may discard its first draft and retry. A connected client receives exactly one terminal event. Treat EOF before a terminal event as incomplete. Keep progress limited to the two public stage names. Source identifiers, draft tokens, and retrieved passages must never appear in progress frames.

Example terminal frame for a General caller asking about Band C:

```text
event: result
data: {"answer":"I don't know.","citations":[]}

```

For HR, the same question should end with the supported salary range and the full Spec 04 citation for `hr-salary-bands / band-structure`. For handbook answers, preserve both chapter and subsection headings.

## 3. Disconnect and cost control

- Use one request-scoped graph task. Watch for disconnects throughout the request, including while retrieval or the provider is silent. Use a single owner for ASGI disconnect detection and a bounded progress channel if the graph and response writer run concurrently.
- On disconnect or failed send, cancel the graph, close in-flight provider responses, and await request-owned tasks in cleanup. Release database resources and keep shared provider clients available for concurrent requests. Propagate cancellation through both Groq and Ollama adapters. A cancellation must bypass fallback, retries and subsequent graph nodes.
- For synchronous reranking already executing in a worker, discard the result and prevent the next node from starting. Closing the upstream connection limits further local work. Remote generation and billing after disconnect depend on the provider.
- A browser client uses `fetch` with the bearer header, JSON body and `signal: controller.signal`. The Stop action calls `controller.abort()` while consuming the response body. Do not automatically resubmit an interrupted POST. A frontend is optional.

## 4. Audit

Reuse the Spec 05 recorder with transport `api` and operation `ask`. Finalize exactly once at stream termination, including denied requests before streaming. Use `answered` or `refused` after successful terminal delivery, `unavailable` for provider failures, `error` for unexpected failures, and `cancelled` for disconnect before terminal delivery. Successful delivery here means the terminal frame's server send completed. A disconnect observed afterward must not overwrite that outcome. Record the actual committed status, including 200 for an accepted stream ending in error or cancellation. Keep the existing audit field allowlist.

## 5. Acceptance tests

| ID | Exercise | Pass condition |
| --- | --- | --- |
| SSE-01 | Use a gated provider fixture and a real HTTP connection. Hold generation open. | Client receives start and progress before provider release. No draft appears. On release, exactly one result matches the JSON endpoint with the same fixture. |
| SSE-02 | Ask the Band C question as HR and General. Exercise a handbook citation and a rewrite that discards its first draft. | Correct scoped results, full citation metadata, exact refusal where applicable, zero discarded text in any frame. |
| SSE-03 | Send invalid credentials with malformed JSON, authenticated invalid input, and a request with a known unavailable handler. | Spec 04 JSON status, body and headers. Zero stream events. |
| SSE-04 | Inject provider timeout or invalid evidence IDs after start. | HTTP 200 with one terminal error, no result, and the correct audit outcome. |
| SSE-05 | Abort over a real socket while retrieval is blocked and, separately, during provider I/O. Exercise both adapter paths with controllable upstream fixtures. | Cancellation observed within two seconds in the local fixture. Upstream request resources close, no retry or later node starts, and there is one cancelled audit event. A concurrent caller completes normally. |
| SSE-06 | Abort around terminal send and inspect captured audit JSON. | Exactly one outcome under either ordering, accurate HTTP status, and no raw question, answer, passage or key. |

Run the existing API and MCP regression suites. In Compose, run the curl example with both assessment keys, then interrupt a slow request with Ctrl-C after start. Inspect `docker compose logs api` using its request ID. Record the provider used and distinguish observed live disconnect behavior from the deterministic adapter checks.
