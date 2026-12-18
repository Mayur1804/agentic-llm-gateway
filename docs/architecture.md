# System Architecture — Agentic LLM Gateway

This document explains the end-to-end architecture of the **Agentic LLM Gateway**, why each module exists, how a request flows through the system, and the production design trade-offs you should be ready to discuss in interviews.

---

## 1. High-Level Component Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients & Agentic Frameworks"]
        OAI["OpenAI Python SDK / curl"]
        LG["LangGraph ReAct Agent\n(agent_demo/langgraph_agent.py)"]
        UI["Streamlit Playground & UI\n(dashboard/app.py)"]
    end

    subgraph Gateway["FastAPI LLM Gateway (app/main.py)"]
        API["OpenAI-Compatible API\nPOST /v1/chat/completions\nGET /v1/models | /metrics | /logs"]
        GUARD["1. Input Guardrails\n(app/guardrails.py)\nPII Redaction + Injection Block"]
        BUDGET["2. Per-Agent Budget Guard\n(app/db.py)\nSQLite Spend Check -> 429 Cap"]
        SMART["3. Smart Query Router\n(app/smart_router.py)\nComplexity Score -> fast / smart"]
        CACHE["4. Exact-Match TTL Cache\n(app/cache.py)\nSHA-256 Key -> Instant $0 Hit"]
        ENGINE["5. LiteLLM Router Engine\n(app/gateway.py)\nLoad Balancing + Retries + Fallbacks"]
        LOG["6. Cost Calculator & Audit Logger\n(app/db.py + app/logging_config.py)"]
    end

    subgraph Providers["LLM Providers (Dynamic Activation via .env)"]
        OLL["Ollama Local\n(qwen2.5:3b — $0)"]
        GRQ["GroqCloud\n(gpt-oss-20b / 120b)"]
        OPENAI["OpenAI\n(gpt-6-luna / gpt-4o-mini)"]
        GEM["Google Gemini\n(gemini-2.5-flash / pro)"]
    end

    subgraph Storage["Persistence"]
        DB[("SQLite\ngateway_logs.db")]
        DLOG[("Structured Debug Logs\ngateway_debug.log")]
    end

    OAI & LG & UI --> API
    API --> GUARD --> BUDGET --> SMART --> CACHE
    CACHE -->|"Cache Hit ($0)"| LOG
    CACHE -->|"Cache Miss"| ENGINE
    ENGINE --> OLL & GRQ & OPENAI & GEM
    ENGINE --> LOG
    LOG --> DB & DLOG
    DB -.->|"/metrics & /logs"| UI
```

---

## 2. Request Lifecycle (Sequence Diagram)

Every request gets a unique correlation ID (`gw-<12 hex chars>`) attached automatically via Python `contextvars` to every debug log line across the pipeline.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client / LangGraph Agent
    participant API as FastAPI (/v1/chat/completions)
    participant G as InputGuardrails
    participant DB as SQLite Budget & Logger
    participant SR as SmartRouter
    participant CA as ResponseCache
    participant R as LiteLLM Router
    participant P1 as Primary Provider (e.g. Groq)
    participant P2 as Fallback Provider (e.g. OpenAI / Ollama)

    C->>API: POST /v1/chat/completions (x-agent-id, model="auto")
    API->>G: Inspect & sanitize messages
    alt Prompt Injection Detected
        G-->>API: GuardrailBlockedError
        API->>DB: Log status="blocked_guardrail"
        API-->>C: HTTP 400 guardrail_blocked
    end
    G-->>API: Sanitized messages (PII masked)

    API->>DB: Check total spend for x-agent-id
    alt Agent Spend >= Budget Cap
        DB-->>API: exceeded=True
        API->>DB: Log status="blocked_budget"
        API-->>C: HTTP 429 agent_budget_exceeded
    end

    API->>SR: Score complexity (length, keywords, code, tools)
    SR-->>API: resolved_tier ("fast-tier" or "smart-tier")

    API->>CA: Lookup SHA-256(tier, sanitized_messages, params)
    alt Cache Hit
        CA-->>API: Cached payload + original_cost_usd
        API->>DB: Log cache_hit=1, cost=$0, savings=original_cost
        API-->>C: HTTP 200 (X-Gateway-Cache-Hit: true)
    else Cache Miss
        API->>R: acompletion(model=resolved_tier)
        R->>P1: Forward request (load balanced)
        alt Primary Fails (429 / 5xx / timeout / simulated)
            P1-->>R: Error
            R->>P2: Automatic failover to backup tier/provider
            P2-->>R: Completion response
        else Primary Succeeds
            P1-->>R: Completion response
        end
        R-->>API: Response + token usage
        API->>CA: Store in TTL cache (if cacheable)
        API->>DB: Compute USD cost & log full audit record
        API-->>C: HTTP 200 + X-Gateway-* headers + gateway_metadata
    end
```

---

## 3. Modularity Map (Feature-by-Feature Code Layout)

Each feature lives in its own single-responsibility module so you can read, test, debug, or swap any component without touching the rest of the system:

| Module | Single Responsibility | Easy Upgrade Path for Large-Scale Production |
| :--- | :--- | :--- |
| `app/logging_config.py` | Structured `DEBUG` logging with async `request_id` correlation via `ContextVar` | Export JSON logs to OpenTelemetry / Datadog / Cloud Logging |
| `app/config.py` + `config.yaml` | Merges `.env` secrets + YAML routing/fallback/budget rules | Pull dynamic config from Consul / AWS AppConfig |
| `app/schemas.py` | OpenAI-compatible Pydantic v2 request/response contracts (supports `tools`, `stream`) | Add `/v1/embeddings` and `/v1/responses` schemas |
| `app/guardrails.py` | Deterministic regex PII redaction & prompt-injection detection (<1 ms) | Add Microsoft Presidio NER or Llama Prompt Guard classifier |
| `app/smart_router.py` | Zero-latency prompt complexity scorer (`auto` -> `fast-tier` vs `smart-tier`) | Replace heuristic with a trained RouteLLM / embedding classifier |
| `app/cache.py` | Thread-safe in-memory TTL exact-match cache + USD savings tracker | Swap `_store` backend to Redis + Qdrant semantic similarity cache |
| `app/db.py` | SQLite audit logging, KPI aggregations, and Per-Agent Budget Guard | Swap SQLite for PostgreSQL + Redis atomic spend counters |
| `app/gateway.py` | Wraps `litellm.Router` (load balancing, retries, fallbacks, cost math, SSE streaming) | Add circuit-breaker telemetry & Prometheus histograms |
| `app/main.py` | FastAPI HTTP layer, OpenAI routes, custom `X-Gateway-*` headers, admin endpoints | Add JWT/virtual-key auth middleware & API rate limiting |

---

## 4. Key Architectural Design Decisions & Trade-Offs

Understanding **why** the gateway works this way is what separates a strong AI Engineer from someone who just copied a tutorial:

1. **Why wrap `LiteLLM` inside `FastAPI` instead of calling LiteLLM directly from your app?**
   - Decouples every AI application and agent from vendor SDKs. Any Python, Node.js, Go, LangChain, or LangGraph client simply sets `base_url="http://<gateway>/v1"`.
   - Centralizes API keys (applications never hold raw `OPENAI_API_KEY` or `GROQ_API_KEY`), governance, guardrails, and spend caps in one controlled perimeter.
2. **Why run Guardrails and Budget Checks *before* opening an SSE stream?**
   - Once HTTP `200 text/event-stream` headers are flushed to the client, you can no longer return an HTTP `400` or `429` status code. Running `_run_preflight()` before creating the `StreamingResponse` guarantees clean error codes even for streaming clients.
3. **Why skip Response Caching when `temperature > 0.7` or `stream=True`?**
   - High-temperature prompts intentionally request creative variation—caching them would break expected diversity.
   - Streaming requests expect incremental SSE chunks rather than a single buffered JSON payload.
4. **Why a Per-Agent Budget Guard (`x-agent-id`) specifically for Agentic AI?**
   - Unlike single-turn chatbots, autonomous agents (ReAct / LangGraph loops) can execute 10–50+ LLM calls per task. A buggy tool or infinite retry loop can burn through API credits in minutes. Attaching `x-agent-id` lets the gateway halt runaway agents automatically with `HTTP 429`.
5. **Why `GATEWAY_MODE` (`local`, `cloud`, `hybrid`)?**
   - Lets developers run the entire test suite and agent demos at **\$0 cost** against local Ollama (`GATEWAY_MODE=local`), deploy purely to cloud providers in production (`GATEWAY_MODE=cloud`), or keep Ollama as an automatic safety-net fallback (`GATEWAY_MODE=hybrid`).
