# Spec 05 — Audit logging

**Depends on** [Spec 04 — Authenticated ask API](04-authenticated-ask-api.md).

**Goal:** Produce one sanitized JSON audit event for every external `POST /ask` call, including authentication and validation failures. Provide the same recorder for the three MCP tools when their transport is implemented. Keep the Spec 04 HTTP contract intact.

## 1. Event contract

Write one JSON object per line to the application container's stdout using a dedicated audit logger. Generate a request ID on entry and emit the event at completion. Use a single handler or sink to prevent duplicate log lines.

| Field | Value |
|---|---|
| `timestamp` | UTC completion time in ISO 8601 format. |
| `request_id` | Server-generated UUID, unique per external call. |
| `transport`, `operation` | `api`, `ask` today. The MCP milestone will supply `mcp` and the invoked tool name when known. |
| `team` | Server-resolved `general`, `hr`, or `finance`; null until authenticated. |
| `query` | For an authenticated, validated question, store its trimmed character length and HMAC-SHA256 fingerprint. Otherwise null. |
| `outcome` | One terminal outcome from the table below. |
| `http_status` | Actual response status, or null if the request ended before a response was produced. |

Example event for the current milestone:

```json
{"timestamp":"2026-12-10T12:50:13Z","request_id":"c9ef3416-1523-441c-af13-035737f90ac8","transport":"api","operation":"ask","team":"general","query":{"length":26,"fingerprint":"<64 lowercase hex characters>"},"outcome":"unavailable","http_status":503}
```

## 2. Ownership and execution

- `audit.py` owns the event schema, safe query descriptor, and JSON recorder. Reuse an existing recorder if present. Use a dedicated HMAC secret from server configuration, independent of bearer credentials. For assessment-local development, a process-local random secret may be used; configure a stable secret when fingerprints must match across restarts. Document that a fingerprint supports correlation but does not reproduce the original question.
- The API request boundary owns the event lifecycle, starting before authentication and ending after the outcome is known. Cover FastAPI validation failures even if route dispatch is skipped. Keep state request-local. The shared auth package resolves identity; retrieval calls, graph nodes, retries and model calls are internal steps within the same external audit event.
- Allowlist the event fields. Exclude raw keys, headers, raw question text, document bodies, prompts, answers and exception messages. Never parse an unauthorized body solely to create an audit event.
- The later MCP integration will use this recorder for search, exact lookup and source listing. For credential rejection before tool dispatch use a generic operation if the tool name is unknown. Restricted and missing lookups use the same public result and audit outcome. No MCP endpoint or new database table is required in this milestone.

## 3. Outcomes

| HTTP result or terminal condition | Audit outcome |
|---|---|
| 200 cited answer | `answered` |
| 200 standard refusal | `refused` |
| 401 rejected credentials | `unauthorized` |
| 422 invalid body | `invalid_request` |
| 503 unconfigured or unavailable workflow | `unavailable` |
| Unexpected server failure | `error` |
| Observed cancellation | `cancelled`; propagate cancellation after recording it |

## 4. Acceptance tests

1. Capture audit events for the Spec 04 HTTP cases. Assert exactly one per request, including missing credentials plus malformed JSON, authenticated validation failure, valid request with an unavailable handler, cited answer, and refusal. Use injected handlers for the two 200 cases.
2. Send concurrent requests with different keys. Verify distinct request IDs and correct teams. A rejected key yields null team and null query.
3. With a fixed test secret, identical trimmed questions have the same fingerprint. Use sentinel strings in a key, question, answer and exception; verify none occurs in the serialized audit output.
4. Verify the public status, headers and JSON body still match Spec 04. Run the existing auth, retrieval and API regression tests.
5. With the current Compose service, call /ask once without a key and once with general_key and a valid question. Check `docker compose logs api` for one unauthorized/401 event and one general unavailable/503 event for those requests.

## 5. Handoff

Update `docs/README.md` with the log inspection command and configuration. Record the query-fingerprint decision in `docs/DECISIONS.md`. Actual questions, expected citations, actual API or MCP responses, and scores belong in the separate evaluation runner. Spec 06 connects LangGraph and the configured chat provider to the existing answer handler.
