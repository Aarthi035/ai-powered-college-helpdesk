# Smart College Helpdesk — an Agentic AI complaint desk

A college helpdesk where complaints are **triaged, researched, drafted, self-critiqued and escalated by a
team of LLM agents** built with LangGraph — with a deterministic keyword engine as a safety net when the
model is unavailable.

The original Flask application (SQLAlchemy + SQLite, Flask-Login, Jinja2, roles *student / staff / admin*)
is preserved. Everything here is an **upgrade on top of it**: same auth, same database, same ORM/escaping
security model.

---

## Table of contents

- [Why it is an *agentic* system](#why-it-is-an-agentic-system)
- [Architecture](#architecture)
- [The agent team](#the-agent-team)
- [Agent graph and control flow](#agent-graph-and-control-flow)
- [Fallback / resilience](#fallback--resilience)
- [Tools](#tools-langchain-tool)
- [Memory](#memory)
- [Data model](#data-model)
- [The Agent Trace panel](#the-agent-trace-panel)
- [Project structure](#project-structure)
- [Quickstart](#quickstart)
- [Demo accounts](#demo-accounts)
- [Routes](#routes)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Tests](#tests)
- [Deployment](#deployment)
- [Security](#security)
- [Frontend / design system](#frontend--design-system)
- [Rubric mapping](#rubric-mapping)
- [Troubleshooting](#troubleshooting)

---

## Why it is an *agentic* system

A single prompt-in / answer-out chain is not agentic. This application demonstrates the full loop:

| Property | How it is implemented |
|---|---|
| **Perception** | Intake node normalises the complaint and redacts PII before any model sees it |
| **Reasoning** | Triage agent classifies category, priority, sentiment and a calibrated confidence score, with stated reasoning |
| **Tool use** | Resolution agent calls LangChain `@tool` functions for similarity search, RAG policy lookup, staff workload and student history |
| **Planning** | Supervisor agent decides the next hop (retry / escalate / continue) from the critic's verdict and the remaining iteration budget |
| **Reflection** | Critic agent reviews triage + draft for correctness, tone, policy consistency and bias, and can send it back — a bounded retry loop |
| **Ethics** | Escalation agent gates sensitive cases (harassment, ragging, mental health, discrimination, safety) to a human and withholds any auto-reply |
| **Memory** | Short-term per-complaint graph state (SQLite checkpointer) + long-term reuse of resolved complaints and feedback ratings |
| **Action** | Routing node assigns the least-loaded staff member, persists everything and notifies the student and the assignee |
| **Observability** | Every step is written to a trace and persisted in `AgentRun`, rendered in the UI and aggregated into admin KPIs |

---

## Architecture

```mermaid
flowchart TB
    subgraph Client["Browser (no build step)"]
        UI["Jinja2 templates<br/>vanilla CSS + JS · Chart.js · Lucide"]
    end

    subgraph Web["Flask application"]
        ROUTES["app.py<br/>app factory + routes"]
        SEC["CSRF · Flask-Limiter<br/>Flask-Login roles"]
        ANA["analytics.py<br/>KPIs · charts · agent table"]
    end

    subgraph Agent["agents/ — LangGraph"]
        GRAPH["StateGraph<br/>AgentState (TypedDict)"]
        LLM["llm.py<br/>timeout · retries · Pydantic<br/>JSON validation"]
        FB["fallback_rules.py<br/>keyword engine"]
        TOOLS["tools.py<br/>5 LangChain tools"]
        RAG["rag.py<br/>ChromaDB + TF-IDF"]
        PRIV["privacy.py<br/>PII redaction"]
    end

    subgraph Data["Persistence"]
        DB[("SQLite<br/>helpdesk.db")]
        CK[("Agent checkpoints<br/>+ Chroma index")]
        KB[["knowledge_base/*.md<br/>8 policy documents"]]
    end

    EXTERNAL["LLM provider<br/>OpenAI gpt-4o-mini<br/>(configurable)"]

    UI --> ROUTES
    ROUTES --> SEC
    ROUTES --> GRAPH
    ROUTES --> ANA
    GRAPH --> PRIV
    GRAPH --> LLM
    GRAPH --> FB
    GRAPH --> TOOLS
    LLM --> EXTERNAL
    TOOLS --> RAG
    RAG --> KB
    RAG --> CK
    GRAPH --> CK
    GRAPH --> DB
    ANA --> DB
```

Deployment shape: a single Flask process (`gunicorn`) serving the UI and running the agent pipeline in
background threads, so a slow model call never blocks a page load.

---

## The agent team

Each agent has its own focused system prompt in [`agents/prompts.py`](agents/prompts.py).

| Agent | Node | Responsibility | Output |
|---|---|---|---|
| **Intake** | `intake_node` | Normalise text, redact emails/phones/Aadhaar/registration numbers before anything leaves the machine | Cleaned text + trace entry listing what was redacted |
| **Triage** | `triage_node` | Category ∈ {Finance, Academic Support, Technical Support, Hostel Management, Library, General}, priority ∈ {High, Medium, Low}, sentiment, confidence 0–1, one-line reasoning | `category`, `priority`, `sentiment`, `confidence`, `ai_reasoning` |
| **Resolution** | `resolution_node` | Calls tools to find similar past complaints and matching policy text, then drafts a reply and suggested steps | `draft_reply`, `resolution_steps`, `similar_cases`, `policy_context` |
| **Duplicate Check** | `duplicate_check_node` | Runs **in parallel** with Resolution: flags probable duplicates of an existing complaint | `duplicate_of`, `duplicate_score` |
| **Critic / Reflection** | `critic_node` | Reviews triage + draft for correctness, tone, policy consistency and bias; returns `pass`/`fail` + feedback. Forces `fail` when confidence < `AGENT_CONFIDENCE_THRESHOLD` (default 0.7) | `critic_verdict`, `critic_feedback`, `reflection_notes` |
| **Supervisor** | `supervisor_node` | Decides the next hop and enforces the retry budget | `next_action` ∈ {retry, escalate, proceed}, `needs_review` |
| **Escalation / Ethics** | `escalation_node` | Flags sensitive cases, forces priority `High`, sets `needs_human` and **clears the draft reply** so nothing is auto-sent | `needs_human`, `escalation_reason`, `sensitive_terms` |
| **Routing / Notifier** | `routing_node` | Picks the staff member with the lowest open workload, persists all agent output, notifies student + assignee (in-app, email if SMTP is configured) | `assigned_staff` |

Every LLM agent requests **structured JSON** and the response is validated with **Pydantic**
(`agents/schemas.py`); a parse failure is retried before the graph degrades.

---

## Agent graph and control flow

```mermaid
flowchart TD
    START([Complaint submitted]) --> INTAKE["Intake<br/>redact PII"]
    INTAKE --> TRIAGE["Triage Agent"]
    TRIAGE --> RES["Resolution Agent<br/>tools: similar cases + policy RAG"]
    TRIAGE --> DUP["Duplicate Check<br/>(parallel branch)"]
    RES --> CRITIC["Critic / Reflection Agent"]
    DUP --> CRITIC
    CRITIC --> SUP{"Supervisor"}
    SUP -- "fail and iterations < 2" --> RES
    SUP -- "proceed / escalate" --> ESC["Escalation / Ethics Agent"]
    ESC --> ROUTE["Route and Notify<br/>least-loaded staff · persist · notify"]
    ROUTE --> DONE([END])
```

- The fan-out from Triage to Resolution **and** Duplicate Check uses two edges, so both run in parallel;
  only `trace` declares a reducer (`Annotated[list, operator.add]`) so the branches merge cleanly.
- The retry loop is a **conditional edge** on the Supervisor node (`_route_after_supervisor`), bounded by
  `AGENT_MAX_ITERATIONS` (default 2). When the budget is exhausted the complaint continues with
  `needs_review = True` instead of looping forever.
- The human handoff is a state flag (`needs_human`) consumed by Routing: escalated cases are never assigned
  automatically, are placed in the human review queue, and the draft reply is discarded.

---

## Fallback / resilience

The LLM is the **primary** path; the heuristics are only a safety net. The graph never crashes because of
an AI outage.

| Trigger | Behaviour |
|---|---|
| No API key, timeout (> `LLM_TIMEOUT`, default 10 s), rate limit, or invalid JSON after `LLM_MAX_RETRIES` (default 2) retries with exponential backoff | `call_structured` returns an `LLMResult` with `error` set — it never raises |
| Triage fails | [`agents/fallback_rules.py`](agents/fallback_rules.py) keyword rules classify the complaint; `confidence` is fixed at **0.5** and `ai_reasoning` reads `"Fallback rules used"` |
| Resolution fails | No LLM call: a deterministic template reply plus the **top policy snippet** from `search_policy_kb` |
| Critic | Skipped (`critic_verdict = "skipped"`), trace entry says so |
| Escalation | **Still runs**, using the sensitive-keyword list — sensitive cases always reach a human |
| Any fallback-mode complaint | `needs_review = True` so a staff member verifies it |
| Every run | `mode` (`llm`/`fallback`), failure reason, latency, tokens and retries are stored in `AgentRun` and shown in the Agent Trace panel and the admin *fallback rate* KPI |

Because the complaint row is committed *before* the agent runs, and `_analysis_worker` records a failed
`AgentRun` + `needs_review` on unexpected errors, **a student's submission can never be lost**.

---

## Tools (`@tool`)

Defined in [`agents/tools.py`](agents/tools.py) — each carries a docstring used as its description, and
every invocation is recorded in the trace (name, input, output, latency, status).

| Tool | Signature | Purpose |
|---|---|---|
| `search_similar_complaints` | `(text, exclude_id=0) -> list[dict]` | Top-3 most similar past complaints (TF-IDF cosine), weighted by the feedback rating of that past resolution |
| `search_policy_kb` | `(query) -> list[dict]` | RAG over `knowledge_base/*.md` via a local vector store (ChromaDB, cosine space, deterministic offline embeddings) with a pure-Python TF-IDF fallback |
| `get_staff_workload` | `(department) -> list[dict]` | Open complaints per staff member, sorted ascending |
| `get_student_history` | `(student_id) -> dict` | Total complaints, recent categories, resolved and previously escalated counts |
| `send_notification` | `(user_id, message) -> dict` | In-app notification, mirrored by email when SMTP is configured |

---

## Memory

- **Short-term** — the LangGraph state itself, checkpointed per complaint thread in SQLite
  (`AGENT_CHECKPOINT_DB`) so a run has its own working memory and can be replayed.
- **Long-term** — resolved complaints, their resolutions and student ratings live in the database and are
  reused by `search_similar_complaints`. Each past case carries a reuse weight
  (`agents/memory.py::feedback_weight`): 4–5★ → `1.0`, 3★ → `0.8`, 1–2★ → `0.5`, unrated → `0.9`.
  A poorly rated resolution therefore contributes less to future drafts.

---

## Data model

`User`, `Complaint` and `Feedback` from the original app, extended — plus two new tables.

**Complaint** (agentic fields added): `confidence`, `sentiment`, `ai_reasoning`, `draft_reply`,
`needs_human`, `human_approved`, `needs_review`, `mode` (`llm`/`fallback`), `agent_trace` (JSON),
`department`, `resolved_at`.

**Notification**: `user_id`, `complaint_id`, `message`, `type`, `is_read`, `created_at`.

**AgentRun**: `run_id`, `complaint_id`, `mode`, `failure_reason`, `steps`, `latency`, `tokens`, `retries`,
`status` (`ok`/`degraded`/`error`), `trace` (JSON), `created_at`.

**Migration** — [`schema.py`](schema.py) `ensure_schema()` runs on startup: it calls `db.create_all()` for
new tables and then adds any missing columns with `ALTER TABLE ... ADD COLUMN`, inspecting the live schema
in a dialect-agnostic way. The shipped `instance/helpdesk.db` keeps working without a reset.

---

## The Agent Trace panel

The key demo feature. Every complaint detail page carries a collapsible **Agent Trace** panel that renders
one `<details>` block per `AgentRun`, showing for each step:

- the step name and the agent that produced it (`Triage Agent`, `Resolution Agent`, …),
- tool calls with their input and output,
- the critic's verdict and feedback, retry decisions, the escalation decision,
- LLM vs fallback mode, per-step latency in ms, and the failure reason when the model was unavailable.

The same trace powers the admin *agent performance* table (calls, average latency, fallback and error
counts per agent) — the UI and the monitoring view are derived from one source of truth.

---

## Project structure

```
.
├── app.py                  # Flask app factory, routes, background analysis worker
├── config.py               # env-driven configuration (no secrets in code)
├── extensions.py           # db / login_manager / csrf / limiter singletons
├── models.py               # User, Complaint, Feedback, Notification, AgentRun
├── schema.py               # additive, dialect-agnostic migration on startup
├── analytics.py            # admin KPIs, chart series, agent performance, eval summary
├── seed.py                 # demo users + ~30 sample complaints (--reset to wipe)
├── requirements.txt
├── agents/
│   ├── graph.py            # StateGraph assembly, checkpointer, run_agent()
│   ├── nodes.py            # one function per agent
│   ├── state.py            # AgentState TypedDict (+ trace reducer)
│   ├── schemas.py          # Pydantic output schemas
│   ├── prompts.py          # focused system prompt per agent
│   ├── llm.py              # timeout, retries, JSON extraction, Pydantic validation
│   ├── fallback_rules.py   # original keyword classifier (safety net)
│   ├── tools.py            # 5 LangChain tools
│   ├── rag.py              # ChromaDB policy index (+ pure-Python TF-IDF fallback)
│   ├── similarity.py       # pure-Python TF-IDF / cosine (no scikit-learn)
│   ├── memory.py           # long-term memory + feedback weighting
│   ├── privacy.py          # PII redaction
│   ├── notifications.py    # in-app + SMTP notification delivery
│   └── tracing.py          # trace_entry() + AgentRun persistence
├── knowledge_base/         # 8 policy markdown documents (fees, hostel, library, exams, IT, …)
├── templates/              # Jinja2: base shell, dashboards, detail + Agent Trace, review queue
├── static/
│   ├── css/app.css         # design system (CSS variables, dark mode, responsive)
│   └── js/app.js           # theme, toasts, notifications, charts, polling, stars
├── evaluation/
│   ├── test_complaints.csv # 60 labelled complaints
│   ├── evaluate.py         # 3-way comparison → CSV + PNG + summary.json
│   └── results/
└── tests/                  # pytest: tools, graph routing, API-failure fallback
```

---

## Quickstart

Requires **Python 3.10+**.

```bash
# 1. install
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

# 2. configure (optional — the app runs without a key, in fallback mode)
copy .env.example .env           # then edit OPENAI_API_KEY=...

# 3. seed demo data (creates instance/helpdesk.db)
python seed.py --reset

# 4. run
python app.py                    # http://127.0.0.1:5000
```

**Verify it works in both modes:**

1. Open <http://127.0.0.1:5000/healthz> — returns JSON with `llm_configured`.
2. Log in as `alice / student123` → **New complaint** → submit a sentence.
3. You get an *"AI is analysing…"* state, then the result card, then the complaint detail page with the
   **Agent Trace** panel expanded.
4. Submit a sensitive complaint (e.g. *"I am being harassed by a senior in the hostel"*): the trace shows
   the escalation step, `needs_human` is set and **no draft reply is stored**.
5. Log in as `finance_staff1 / staff123` → the department queue (sorted by priority) and the **Human review
   queue** for the escalated case.
6. Log in as `admin / admin123` → KPIs, charts, agent performance table, *fallback rate*.

**Run with no API key at all** to demo resilience: unset `OPENAI_API_KEY`, submit a complaint, and watch
the trace report `mode=fallback`, `"Fallback rules used"`, the critic skipped, escalation still applied, and
`needs_review` set on the complaint.

---

## Demo accounts

| Role | Username | Password |
|---|---|---|
| Student | `alice`, `bob`, `carol` | `student123` |
| Staff | `{first_word_of_department}_staff1` / `_staff2` — e.g. `finance_staff1`, `hostel_staff2` | `staff123` |
| Admin | `admin` | `admin123` |

`python seed.py --reset` wipes and rebuilds the database with ~30 complaints, feedback, notifications and
realistic `AgentRun` traces so the dashboards are populated immediately.

---

## Routes

| Route | Access | Purpose |
|---|---|---|
| `/`, `/healthz` | public | Landing page, health probe |
| `/register`, `/login`, `/logout` | public | Split-screen auth |
| `/dashboard` | student | Greeting, stat cards, complaint list with status stepper |
| `/submit` | student | New complaint (rate limited), char counter, saved before analysis |
| `/view_complaint/<id>` | owner / dept staff / admin | Detail, timeline, AI draft, **Agent Trace** |
| `/api/complaint/<id>/analysis` | owner / dept staff / admin | JSON status polled by the "AI is analysing" state |
| `/staff` | staff, admin | Department queue: filters, priority sort, workload, editable AI draft |
| `/staff/complaint/<id>/status`, `/reply` | staff, admin | One-click status update, approve & send reply |
| `/review`, `/review/<id>/decision` | staff, admin | Human review queue: approve / edit / reject |
| `/admin`, `/admin/users` | admin | KPIs, charts, agent performance, evaluation, user management |
| `/api/notifications`, `/api/notifications/read` | logged in | Notification bell |
| `/feedback/<complaint_id>` | owner | 5-star rating + comment |

---

## Configuration

All settings come from environment variables (optionally a local `.env`); nothing is hard-coded.

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | `dev-secret-change-me` | Flask session signing — **set this in production** |
| `DATABASE_URL` | `sqlite:///helpdesk.db` | SQLAlchemy database URI |
| `LLM_PROVIDER` | `openai` | Provider label |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `OPENAI_API_KEY` / `LLM_API_KEY` | *(empty)* | Empty ⇒ the app runs in fallback mode |
| `OPENAI_BASE_URL` | *(empty)* | Point at any OpenAI-compatible endpoint (e.g. Ollama) |
| `LLM_TIMEOUT` | `10` | Per-call timeout in seconds |
| `LLM_MAX_RETRIES` | `2` | Retries per LLM call, with exponential backoff |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature |
| `AGENT_MAX_ITERATIONS` | `2` | Critic/supervisor retry budget |
| `AGENT_CONFIDENCE_THRESHOLD` | `0.7` | Below this the critic is forced to fail |
| `AGENT_CHECKPOINT_DB` | `instance/agent_checkpoints.sqlite` | Short-term memory store |
| `AGENT_ASYNC` | `true` | Run the pipeline in a background thread (`0` = inline, used by tests) |
| `RATELIMIT_COMPLAINT` | `20/hour` | Rate limit on the complaint endpoint |
| `RATELIMIT_STORAGE_URI` | `memory://` | Limiter backend (use Redis in production) |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`, `SMTP_USE_TLS` | *(empty)* | Optional email mirror of in-app notifications |

---

## Evaluation

```bash
python evaluation/evaluate.py
```

Compares three configurations over the 60 labelled complaints in
[`evaluation/test_complaints.csv`](evaluation/test_complaints.csv) (text, expected category, expected
priority, sensitive flag):

| Configuration | What runs |
|---|---|
| **(a) keyword-only** | The original rule engine in `fallback_rules.py` — the baseline |
| **(b) agent, LLM mode** | The full LangGraph pipeline with the model enabled |
| **(c) agent, forced fallback** | The same graph with the LLM disabled, proving graceful degradation |

Reported per configuration: **accuracy** (category and priority), **per-class precision / recall / F1**,
**confusion matrices**, **escalation recall** on sensitive cases, **average latency** and **retry rate**.

Artifacts land in `evaluation/results/`:

- `results.csv` — the full metric table,
- `summary.json` — the summary the **admin dashboard** renders,
- PNG charts — metric comparison, confusion matrices and latency.

---

## Tests

```bash
pytest -q
```

- `tests/test_tools.py` — each tool in isolation: similarity ranking and the `exclude_id` guard, policy RAG
  hits, workload ordering, student history, notification persistence.
- `tests/test_graph.py` — graph wiring (nodes present, retry conditional), full runs in LLM mode with a
  stubbed model, and the **API-failure simulation**: with the LLM forced to fail the complaint is still
  saved, classified by the keyword rules, escalated when sensitive, and routed to a human — and the run is
  recorded as `mode="fallback"`.

Tests run the graph inline (`AGENT_ASYNC=0`) against a temporary database.

---

## Deployment

Containerised and ready for Render / Railway / any Docker host (gunicorn).

```bash
docker build -t college-helpdesk .
docker run -p 8000:8000 --env-file .env college-helpdesk
```

- [`Dockerfile`](Dockerfile) — slim Python base, gunicorn with a single long-lived worker (the graph,
  Chroma index and rate limiter live in-process), non-root user.
- [`render.yaml`](render.yaml) — Render blueprint: `gunicorn -w 1 -k gthread --threads 8 --timeout 120 app:app`,
  `/healthz` health check, environment placeholders.
- **Public demo tip:** leave `OPENAI_API_KEY` unset to demo the fallback path for free, or set it to demo
  the full LLM path. `RATELIMIT_COMPLAINT` protects the public instance.

---

## Security

Preserved from the original app, plus hardening for the agent layer.

- **Auth & roles** — Flask-Login sessions; `role_required()` guards every view; `can_view_complaint()`
  scopes complaint access (owner / department / admin).
- **SQL** — 100% SQLAlchemy ORM, no string-built SQL.
- **XSS** — Jinja2 auto-escaping is on; the Agent Trace is rendered with `{{ }}`, never `|safe`.
- **CSRF** — Flask-WTF `CSRFProtect` on every state-changing route, including the JSON notification calls.
- **Rate limiting** — Flask-Limiter on the complaint submission endpoint.
- **Input validation** — length bounds (`10 … 4000` chars) server-side, `maxlength` client-side,
  structured LLM output validated by Pydantic before it is trusted.
- **Privacy** — emails, phone numbers, Aadhaar and registration numbers are redacted *before* any text is
  sent to a model, and the redaction is recorded in the trace.
- **Ethics** — sensitive categories never receive an automatic reply; they are forced to `High` priority and
  placed in a human queue.
- **Secrets** — environment only; never logged, never committed (`.env` is git-ignored, `.env.example` is
  the documented template). Passwords are hashed (legacy plaintext rows are upgraded on first login).
- **Failure containment** — a tool or LLM failure is caught, traced, and degrades to rules; the submission
  is already persisted.

---

## Frontend / design system

Vanilla CSS + minimal JS — no framework, no build step.

- **Tokens** in `static/css/app.css`: primary indigo `#4F46E5`, slate neutrals, `#F8FAFC` background,
  white cards with 12–16 px radius and subtle shadows, 8 px spacing scale, 150 ms transitions.
- **Priority pills**: High red, Medium amber, Low green. **Dark mode** toggle persisted in `localStorage`.
- **Mobile-first and accessible**: collapsing sidebar, contrast-checked colours, visible focus states,
  labelled controls, `prefers-reduced-motion` respected, progressive enhancement (pages work with JS off).
- **Components**: stat cards, CSS status stepper, timeline, collapsible trace, empty states, skeleton
  loaders, toasts, 5-star rating, Chart.js doughnut/bar/line charts fed by JSON payloads from the server.

---

## Rubric mapping

| Criterion | Where to look |
|---|---|
| GenAI & agent architecture | `agents/graph.py`, `agents/nodes.py`, `agents/state.py`, the Mermaid diagram above |
| Reflection, reasoning, ethics | `critic_node` + `supervisor_node` retry loop, `escalation_node`, `privacy.py` |
| Tool use & planning | `agents/tools.py` (5 tools), `agents/rag.py`, `supervisor_node` routing decisions |
| Workflow design & deployment | complaint → analysis → assignment → human review → feedback; `Dockerfile`, `render.yaml`, `seed.py` |
| Application & documentation | the UI itself, this README, `evaluation/`, `pytest` suite, the **Agent Trace** panel |

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Everything is `mode=fallback` | No `OPENAI_API_KEY`. Set it in `.env`, or keep it unset to deliberately demo the fallback path |
| `invalid_json` errors in the trace | The model ignored the JSON instruction; the call is retried `LLM_MAX_RETRIES` times, then the run degrades gracefully |
| Analysis never finishes in the UI | The pipeline runs in a background thread — check the server console and `/healthz`; set `AGENT_ASYNC=0` while debugging to run inline |
| ChromaDB cannot start | `agents/rag.py` falls back to a pure-Python TF-IDF index automatically; delete `instance/chroma_kb` to force a rebuild |
| Windows crash (`0xC0000005`) under load | Historically caused by scikit-learn's BLAS runtime clashing with ChromaDB's hnswlib in worker threads — why this project uses the pure-Python `agents/similarity.py` instead of scikit-learn |
| Stale demo data | `python seed.py --reset` |
