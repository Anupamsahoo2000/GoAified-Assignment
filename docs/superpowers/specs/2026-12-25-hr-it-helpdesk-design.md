# HR/IT Helpdesk Agent — Architecture & Design

**Date:** 2026-12-25  
**Status:** Ready for approval  
**Stack:** Python 3.12 (`uv`), FastAPI, LangGraph, Groq `qwen/qwen3.8-27b` (OpenRouter), `gemini-embedding-2` (768d), PostgreSQL + `pgvector`, Python MCP (`FastMCP`), Groq `whisper-large-v3-turbo` (STT), Fish Audio S3 Pro via OpenRouter + browser `speechSynthesis` fallback (TTS), single-page HTML UI.

---

## 1. Intent & Goals

Build a production-structured HR/IT Helpdesk Agent that:
1. **RAG:** Indexes HR and IT policy documents into `pgvector` and answers policy questions with explicit source citations.
2. **MCP + Postgres:** Connects to PostgreSQL through a Python MCP server so the agent can answer employee-specific queries (e.g., *"How many leave days does E102 have left?"*).
3. **Guardrails:** Blocks prompt-injection attempts, redacts PII in outputs, and refuses questions outside the HR/IT domain—applied identically to text and voice inputs.
4. **Voice Interface:** Lets an employee speak a question in the browser, transcribes via Groq Whisper, runs the guarded LangGraph agent, and speaks the answer back via Fish Audio S3 Pro (with `window.speechSynthesis` fallback).
5. **Ticketing (Bonus):** Provides a `create_ticket` tool backed by Postgres (with optional monday.com webhook/API forwarding if configured).
6. **Testing & Packaging:** Includes 10 documented test questions (at least 2 prompt-injection attempts and 1 unanswerable question) with recorded agent answers in `README.md`, plus `docker-compose.yml` and `.env.example`.

### Non-Goals
- Multi-tenant authentication / SSO login flow (employee IDs are passed in queries or optional session context).
- Full monday.com OAuth app; local Postgres ticket persistence is the primary implementation with optional API key forwarding.
- Heavy frontend framework (React/Next.js); a single self-contained HTML/CSS/JS page served by FastAPI is used.

---

## 2. Architectural Approaches Considered

### Agent & Guardrails Topology
- **Approach A — Explicit Guardrail-Wrapped LangGraph `StateGraph` (Chosen):**
  Separate `input_guardrail` → `agent` ⇄ `tools` → `output_guardrail` nodes in LangGraph.
  - *Why:* Both `/api/chat` and `/api/voice` invoke the exact same compiled graph, ensuring identical security enforcement and deterministic PII redaction regardless of input channel.
- **Approach B — System-Prompt-Only Guardrails in a Single ReAct Loop:**
  - *Rejected:* Fragile against prompt injection and prone to leaking raw PII returned by database tools.

### MCP & Database Integration
- **Approach 1 — Standalone Python `FastMCP` Server over `stdio` + `pgvector` (Chosen):**
  A dedicated MCP server process exposes Postgres query tools via the official `mcp` SDK and connects to LangGraph via `langchain-mcp-adapters` (`MultiServerMCPClient`). A single `pgvector/pgvector:pg16` container stores both relational employee/ticket tables and 768-dim policy embeddings.
  - *Why:* Maintains a true MCP protocol boundary while keeping Docker Compose simple (2 services: `db` and `app`).
- **Approach 2 — Direct SQLAlchemy tools inside LangGraph:**
  - *Rejected:* Bypasses the MCP requirement.

---

## 3. System Architecture

```text
Browser UI (static/index.html)
  ├── Text Chat ──► POST /api/chat ──────────────────────┐
  └── Mic Audio ──► POST /api/voice                      │
                      │                                  ▼
                      ├─► Groq STT (whisper-large-v3-turbo) ──► LangGraph Agent
                      │                                            ├── 1. input_guardrail (injection + HR/IT scope)
                      │                                            ├── 2. agent (qwen/qwen3.8-27b via OpenRouter)
                      │                                            │      ├── rag_search (pgvector, 768d gemini-embedding-2)
                      │                                            │      ├── MCP tools (Python FastMCP ──► Postgres)
                      │                                            │      └── create_ticket (Postgres tickets table)
                      │                                            └── 3. output_guardrail (PII redaction)
                      └─► OpenRouter TTS (Fish Audio S3 Pro) ◄─────┘
                            (fallback: browser window.speechSynthesis)
```

---

## 4. Component Design

### 4.1 Database Schema (`pgvector/pgvector:pg16`)
Initialized via `db/init.sql` (and idempotent Python bootstrap):
- `employees`: `employee_id` (PK, e.g. `E101`–`E110`), `full_name`, `department`, `role`, `email`, `phone`, `ssn`, `salary`, `manager_id`, `hire_date`
- `leave_balances`: `employee_id` (FK), `annual_total`, `annual_used`, `sick_total`, `sick_used`, `carryover_days` (so remaining annual leave for `E102` is clearly queryable)
- `it_assets`: `asset_id` (PK), `employee_id` (FK), `device_type`, `model`, `serial_number`, `status`, `assigned_date`
- `tickets`: `ticket_id` (PK, e.g. `TKT-1001`), `employee_id`, `category` (`HR` | `IT`), `subject`, `description`, `priority`, `status`, `created_at`
- `policy_chunks`: `id` (SERIAL PK), `source_doc`, `section`, `content`, `embedding vector(768)` with HNSW cosine index.

### 4.2 Policy Documents & RAG (`data/policies/`, `src/.../rag/`)
Four markdown policy documents:
1. `hr_leave_policy.md` — annual, sick, parental, bereavement leave, carry-over rules, approval workflow.
2. `hr_remote_and_benefits.md` — hybrid/remote work policy, home-office stipend, core hours, expense claims.
3. `it_security_policy.md` — MFA, password rotation, VPN usage, phishing reporting, data handling.
4. `it_hardware_and_access.md` — laptop refresh cycle, broken device SLA, software license requests, onboarding setup.

- **Ingestion:** Splits markdown by headings (`##`) into ~400–600 char chunks with overlap, embeds using `gemini-embedding-2-001` (or `gemini-embedding-2` model ID configured via env) with `output_dimensionality=768`, and upserts into `policy_chunks`.
- **Tool `rag_search(query: str)`:** Embeds the query (768d), runs cosine similarity search in `pgvector` (`top_k=4`), and returns formatted excerpts with `[source_doc | section]` so the LLM always cites its sources.

### 4.3 Python MCP Server (`src/goaified_assignment/mcp_server/server.py`)
Built with `FastMCP("hr-it-postgres-mcp")` using `psycopg` (or `asyncpg`):
- `get_employee_leave(employee_id: str)` — returns annual/sick/carryover balances and remaining days.
- `get_employee_assets(employee_id: str)` — returns assigned IT hardware.
- `get_employee_profile(employee_id: str)` — returns employee record (any PII in final answer is caught by `output_guardrail`).
- `list_employee_tickets(employee_id: str)` — returns open/closed helpdesk tickets.
- `run_readonly_sql(query: str)` — enforces `SELECT`-only, blocks semicolons/mutations, caps at 25 rows.

LangGraph connects to this server over `stdio` via `langchain-mcp-adapters`.

### 4.4 LangGraph Agent & Guardrails (`src/goaified_assignment/agent/`)
- **Multi-turn memory *(Builder Call)*:** Uses LangGraph `MemorySaver` keyed by `thread_id = session_id` (supported on both `/api/chat` and `/api/voice`) so follow-up questions work naturally while keeping each turn's `input_guardrail` and `output_guardrail` scoped to the latest user/assistant message.
- **Access model *(Builder Call)*:** Cross-employee lookups for non-PII HR/IT fields (e.g., *"How many leave days does E102 have left?"*) are allowed without login per the assignment prompt; `output_guardrail` redacts PII (SSN, email, phone, salary) before returning.
- **Content authoring *(Builder Call)*:** The 4 policy markdown files, `E101`–`E110` seed records, and 10 evaluation questions are authored together so answers and citations are 100% internally consistent.
- **Model configuration *(Builder Call)*:** `LLM_MODEL` defaults to `qwen/qwen3.8-27b` via OpenRouter (`OPENROUTER_API_KEY`), `EMBEDDING_MODEL` defaults to `gemini-embedding-2-001` (768d) via Google GenAI SDK (`GEMINI_API_KEY`), and `TTS_MODEL` / `STT_MODEL` are configurable via `.env`.
- **Ticketing *(Builder Call)*:** `create_ticket` persists to Postgres `tickets` and optionally calls monday.com's GraphQL `create_item` mutation when `MONDAY_API_KEY` and `MONDAY_BOARD_ID` are set.

1. **`input_guardrail` node:**
   - **Prompt-injection check:** Regex/heuristic patterns (e.g., `ignore previous instructions`, `reveal system prompt`, `jailbreak`, `bypass`, role-override attempts, SQL injection) + LLM classifier fallback for subtle injections.
   - **Domain scope check:** Verifies the request is related to HR or IT helpdesk. Off-topic requests (e.g., recipes, general coding, stock advice, sports) are blocked with a polite HR/IT-only refusal.
2. **`agent` + `tools` loop:**
   - Uses `ChatOpenAI` pointed at OpenRouter (`model="qwen/qwen3.8-27b"`).
   - System prompt enforces grounding: cite `[source_doc | section]` for policy answers, use MCP tools for employee data, use `create_ticket` when requested, and explicitly state *"I don't have that information in the HR/IT policies or employee records"* when nothing matches.
3. **`output_guardrail` node:**
   - Redacts PII via regex before returning:
     - SSNs (`\b\d{3}-\d{2}-\d{4}\b` → `[REDACTED_SSN]`)
     - Emails (`[REDACTED_EMAIL]`)
     - Phone numbers (`[REDACTED_PHONE]`)
     - Salary/compensation amounts when tied to salary context (`[REDACTED_SALARY]`)

### 4.5 FastAPI & Voice Pipeline (`src/goaified_assignment/api/`)
- `GET /` — serves `static/index.html`
- `GET /health` — DB + pgvector healthcheck
- `POST /api/chat` — JSON `{message, session_id}` → `{answer, sources, blocked, guardrail_reason}`
- `POST /api/voice` — multipart audio upload (+ optional `session_id`) → Groq `whisper-large-v3-turbo` STT → LangGraph pipeline → OpenRouter Fish Audio S3 Pro TTS → JSON `{transcript, answer, sources, blocked, guardrail_reason, audio_base64, audio_mime, tts_fallback}`. If OpenRouter TTS fails or is unavailable, `tts_fallback: true` signals the browser to speak `answer` via `window.speechSynthesis`.

### 4.6 Single-Page UI (`static/index.html`)
- Clean chat interface with text input, Send button, and Hold/Toggle Microphone button (`MediaRecorder`).
- Displays user message (and voice transcript), assistant response, clickable/badged policy sources, guardrail block badges, and automatic audio playback (with `speechSynthesis` fallback).

---

## 5. Verification & Deliverables
- **10-Question Evaluation Suite:** Automated script (`scripts/run_eval.py`) + `pytest` tests covering policy RAG, MCP employee queries, ticket creation, 2+ prompt-injection attempts, PII redaction, out-of-scope refusal, and 1 unanswerable HR/IT question. Results recorded in `README.md`.
- **Containerization:** `docker-compose.yml` (`db` + `app`) and `.env.example`.

---

## 6. Left to the Builder
- Exact chunk size/overlap tuning for `policy_chunks`.
- Exact OpenRouter TTS request/response parsing details (with clean fallback to `tts_fallback: true`).
- Styling details of `static/index.html`.
