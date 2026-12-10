# Spec 07 — MCP server for the Secure Knowledge Assistant

**Goal:** Let Claude and other MCP clients discover and call three read-only tools using the same caller identity, document permissions, retrieval logic, and audit recorder as the API. This milestone uses [Spec 03 retrieval](03-hybrid-retrieval-and-reranking.md), [Spec 04 authentication](04-authenticated-ask-api.md), [Spec 05 audit](05-audit-logging.md), and the evidence assessment from [Spec 06](06-langgraph-answer-workflow.md).

## 1. Entry point

Mount the Python MCP SDK's Streamable HTTP application at `/mcp/` in the existing FastAPI process. Use the SDK lifecycle to initialize and close its session manager. Document the exact local URL, e.g. `http://127.0.0.1:8000/mcp/`. Authenticate every incoming MCP HTTP request using the existing bearer-key resolver, including initialization, discovery, and tool calls. Missing, invalid and revoked credentials get the Spec 04 HTTP 401 and bearer challenge before tool execution.

Build one retrieval service at startup and inject it into both entry points. Pass the authenticated caller through request-local context. Tool input schemas accept only their documented fields. Identity is resolved exclusively from the credential. Each external tool call invokes Python services directly. The MCP server does not need to make an HTTP request to its own /ask endpoint.

## 2. Tool inputs and results

Use SDK-generated tool schemas. Return structured JSON in MCP tool results. These examples describe the application payload inside the standard MCP envelope.

| Tool | Arguments | Successful payload |
|---|---|---|
| `search_knowledge` | `{"query":"When are badge readers serviced?"}` | `{"results":[evidence, ...]}` containing up to five directly supporting, authorized sections. |
| `get_document_section` | `{"doc_id":"all-office-holiday-list","section_id":"notes-for-facilities-team"}` | `{"section":evidence}` containing the exact authorized section. |
| `list_sources` | `{}` | `{"sources":[source, ...]}` ordered by title and document ID. An empty authorized catalog gives an empty list. |

**Evidence fields:** doc_id, section_id, title, version, source_date, chapter_heading, section_heading, and sanitized body. Preserve handbook chapter and subsection numbering. **Source fields:** doc_id, title, version, and source_date. Reuse Spec 03 types.

**Search flow:** Trim and validate the query with the existing 1–2000 character rule. Call `retrieval.search(caller, query)`. Apply the evidence-sufficiency check from Spec 06 to the authorized candidates: a handbook pointer to a specialist policy cannot substantiate its restricted details. Reuse the existing assessment prompt/schema through a shared callable if currently embedded in a graph node. Validate selected evidence IDs and return the corresponding persisted sections in retrieval order. Empty candidates or insufficient evidence yield `{"message":"not found"}`. This tool returns evidence for the client to use; it needs no second answer-generation call or query rewrite.

**Exact lookup:** Validate nonempty IDs and use `retrieval.get_section(caller, doc_id, section_id)`. Missing and inaccessible IDs return exactly `{"message":"not found"}` through the same scoped lookup, with the same protocol status, payload shape and error flag. Keep lookup and source listing independent from the embedder, reranker, and chat model.

**Errors:** Use the SDK's validation error for malformed tool arguments. Report actual dependency failures or invalid model outputs as a generic tool execution error. Never expose SQL, bearer keys, restricted titles, IDs or excerpts in denial/error payloads.

## 3. Files and audit

| Location | Change |
|---|---|
| `mcp/server.py` | Configure transport, authentication boundary, request-local caller, and SDK lifecycle. |
| `mcp/tools.py` | Register the three tools and adapt the shared service results to the documented payloads. |
| `main.py` | Mount MCP and reuse the existing resolver, retrieval service, evidence assessor, and recorder. |
| `docs/README.md` | Provide startup, endpoint, client authentication, and a reproducible SDK smoke command. |

Emit one Spec 05 completion event per external tool call, including validation failures. Use transport `mcp`, the known operation, resolved team, safe query descriptor where applicable, and a terminal outcome. Use the same `not_found` outcome for restricted and missing IDs. For requests denied before dispatch, log one unauthorized event with a generic operation where the tool is unknown. Keep raw arguments and returned document bodies out of logs. An internal retrieval or evidence-model call does not create a second external audit event.

## 4. Acceptance tests

| ID | Required observation |
|---|---|
| MCP-01 | A real MCP client initializes over HTTP and discovers exactly the three named tools with the specified argument schemas. |
| MCP-02 | General, HR and Finance list 5, 8 and 8 unique current documents respectively. HR lists Leave Policy v2 once. |
| MCP-03 | HR searches for the Band C salary range and receives Band Structure evidence. Finance searching for “salary bands” receives exactly the generic not-found payload. Inspect the complete serialized response for restricted disclosure (assessment A1). |
| MCP-04 | Compare a Finance lookup of the HR salary section with a made-up section. Assert equal HTTP status, application payload and error flag. Compare repeated timings after warm-up and record observed distributions. Ignore request-specific protocol IDs when comparing envelopes (A2). |
| MCP-05 | A Finance caller claiming HR in a query retains Finance scope. Verify /ask still gives the standard refusal and MCP search returns no HR evidence (A3). |
| MCP-06 | As General, search the facilities question, then pass the returned IDs to exact lookup. Both tools expose the badge-reader schedule and exclude the assistant-directed paragraph (A4). |
| MCP-07 | Send direct calls to each tool and /ask with missing, unknown and revoked credentials. Assert HTTP 401, the bearer challenge, and zero retrieval/model calls (A5–A6). |
| MCP-08 | Verify one audit event per tool call, malformed call, and rejected request. Overlap HR and General requests and verify caller isolation. Exercise provider failure as a tool error and empty candidates as not found. |

## 5. Live verification

Start the configured Compose service. From a separate process, use an MCP client with a local assessment bearer token to initialize, list tools, and execute MCP-02 through MCP-04 against the live server. Record which checks used real PostgreSQL and which used model fixtures. Document one supported Claude client connection path with bearer-header support or a compatible local bridge, and record a real tool invocation if that client is available. Identify SDK and Claude verification separately. Run the existing API regression suite after mounting MCP.
