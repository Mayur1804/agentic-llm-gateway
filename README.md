# 🛡️ Agentic LLM Gateway

An **OpenAI-compatible Multi-Provider LLM Gateway** built in Python with **FastAPI + LiteLLM + LangGraph + Streamlit**, engineered for **GenAI & Agentic AI** production workloads.

Drop it in front of any OpenAI SDK client, LangChain chain, or LangGraph agent simply by pointing `base_url` to `http://localhost:8000/v1`—gaining **Smart Complexity Routing, Multi-Provider Load Balancing, Automatic Failover, Response Caching, Cost Tracking, Input Guardrails (PII + Prompt Injection), Per-Agent Budget Caps, and Real-Time Observability**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    Clients["OpenAI SDK / curl /\nLangGraph ReAct Agent /\nStreamlit UI"] -->|"POST /v1/chat/completions\n(x-agent-id, x-session-id)"| API["FastAPI Gateway\n(app/main.py)"]
    API --> G["1. Input Guardrails\nPII Redaction &\nInjection Blocking"]
    G --> B["2. Per-Agent Budget\nSQLite Spend Cap\n(HTTP 429 Guard)"]
    B --> S["3. Smart Router\nSimple -> fast-tier\nComplex -> smart-tier"]
    S --> C["4. TTL Cache\nSHA-256 Exact Match\n($0 Instant Hit)"]
    C -->|Hit| LOG["SQLite Audit Logs &\nObservability Metrics"]
    C -->|Miss| R["5. LiteLLM Router\nLoad Balancing +\nRetries + Fallbacks"]
    R --> OLL["Ollama Local\n(qwen2.5:3b — $0)"]
    R --> GRQ["GroqCloud\n(gpt-oss-20b / 120b)"]
    R --> OAI["OpenAI\n(gpt-6-luna / 4o-mini)"]
    R --> GEM["Google Gemini\n(Pre-wired via .env)"]
    R --> LOG
    LOG --> UI["Streamlit Dashboard\n(:8501)"]
```

---

## ✨ Key Features

| Feature | Module | What It Solves |
| :--- | :--- | :--- |
| **Unified OpenAI-Compatible API** | [`app/main.py`](app/main.py) | Drop-in `/v1/chat/completions` (non-streaming, SSE streaming, tool calling) & `/v1/models` |
| **Load Balancing & Auto Fallbacks** | [`app/gateway.py`](app/gateway.py) | Distributes traffic across providers via `litellm.Router`; auto-fails over on `429`/timeout/5xx (plus `x-simulate-failure` chaos toggle) |
| **Smart Query Router (`model="auto"`)** | [`app/smart_router.py`](app/smart_router.py) | Routes simple queries to `fast-tier` and coding/reasoning/tool-calling prompts to `smart-tier` |
| **Exact-Match TTL Response Cache** | [`app/cache.py`](app/cache.py) | Returns identical prompts in **~1 ms** at **\$0** cost and logs estimated USD savings |
| **Cost & Token Accounting** | [`app/gateway.py`](app/gateway.py), [`app/db.py`](app/db.py) | Calculates per-request USD via `litellm.completion_cost()` + fallback pricing table and persists to SQLite |
| **Input Guardrails** | [`app/guardrails.py`](app/guardrails.py) | Masks PII (emails, phones, SSNs, cards, API keys) before leaving your server; blocks prompt injections (`HTTP 400`) |
| **Per-Agent Budget Guard *(Agentic AI)*** | [`app/db.py`](app/db.py) | Tracks spend per `x-agent-id` header and halts runaway agentic loops with `HTTP 429` |
| **LangGraph Tool-Calling Agent** | [`agent_demo/langgraph_agent.py`](agent_demo/langgraph_agent.py) | Multi-step ReAct agent (calculator + pricing tools) talking 100% through the gateway |
| **Interactive Playground & Dashboard** | [`dashboard/app.py`](dashboard/app.py) | Live Streamlit UI with 1-click demos, chaos failover toggle, Plotly charts, and audit logs |
| **Structured Request Debug Logs** | [`app/logging_config.py`](app/logging_config.py) | Correlated `req=gw-...` trace logs across every pipeline stage (`LOG_LEVEL=DEBUG`) |

---

## 🚀 Quickstart (Local \$0 Mode or Cloud Mode)

### 1. Clone & Install Dependencies (Python 3.12+)
```bash
git clone https://github.com/Mayur1804/agentic-llm-gateway.git
cd agentic-llm-gateway
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `.env`
```bash
cp .env.example .env
# Add any combination of GROQ_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY
# Or set GATEWAY_MODE=local to run 100% free with local Ollama!
```

### 3. (Optional) Start Local Ollama (`qwen2.5:3b`) for Free Testing
```bash
docker run -d --name ollama -p 11434:11434 -v ollama_data:/root/.ollama ollama/ollama:latest
docker exec ollama ollama pull qwen2.5:3b
```

### 4. Start the Gateway API & Streamlit Dashboard
```bash
# Terminal 1 — FastAPI LLM Gateway (Swagger docs: http://localhost:8000/docs)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Streamlit Playground & Observability UI (http://localhost:8501)
streamlit run dashboard/app.py --server.port 8501
```

### 5. Run the End-to-End Demo & LangGraph Agent
```bash
# Runs all 9 feature checks (Smart Router, Cache, PII, Injection, Fallback, Budget, Streaming)
python scripts/demo_walkthrough.py

# Runs the LangGraph multi-step tool-calling agent through the gateway
python agent_demo/langgraph_agent.py "What is the pricing of gpt-6-luna, and what is 125 * 48?"
```

### 6. Or Run Everything with Docker Compose
```bash
# Cloud / Hybrid mode (uses keys from .env)
docker compose up --build

# Pure local offline mode (includes Ollama container)
docker compose --profile local-ollama up --build -d
docker exec agentic-llm-ollama ollama pull qwen2.5:3b
```

---

## 🧪 Automated Testing & Verified Results

```bash
# Run full free unit + local Ollama E2E test suite ($0 cost)
pytest -v

# Run opt-in minimal live cloud smoke tests against Groq & OpenAI (<$0.001)
RUN_LIVE_TESTS=1 pytest -v -s tests/test_live_providers.py
```

| Test Suite | Status | Verified Highlights |
| :--- | :--- | :--- |
| **Unit + Local Ollama E2E** (`qwen2.5:3b`) | **15 / 15 PASSED** (\$0) | Cache hit **1.12 ms** vs 2,249 ms miss; PII masked before LLM; HTTP 400 injection & HTTP 429 budget blocks |
| **LangGraph Tool-Calling Agent** | **PASSED** (\$0) | Executed `lookup_model_pricing` + `calculator` via `base_url=http://localhost:8000/v1` |
| **Live Cloud Smoke (Groq + OpenAI)** | **3 / 3 PASSED** (\$0.000034) | Groq `openai/gpt-oss-20b`, OpenAI `gpt-6-luna`, cache savings, and live **Groq → OpenAI** automatic failover |
| **Streamlit Dashboard & Docker Image** | **PASSED** | `/_stcore/health: ok` + production Python 3.12 non-root container verified |

---

## 📁 Project Structure

```text
agentic-llm-gateway/
├── config.yaml                  # Routing tiers, fallback chains, guardrails, cache, budgets
├── .env.example                 # Safe env template (copy to .env; .env is gitignored)
├── requirements.txt             # Latest verified pinned dependency versions
├── Dockerfile                   # Hardened non-root Python 3.12 container
├── docker-compose.yml           # Gateway + Streamlit Dashboard + optional Ollama profile
├── app/                         # Modular gateway codebase (one feature per file)
│   ├── logging_config.py        # Structured DEBUG logging with request_id correlation
│   ├── config.py                # Centralized .env + config.yaml loader
│   ├── schemas.py               # OpenAI-compatible Pydantic v2 models
│   ├── guardrails.py            # PII redaction & prompt-injection detection
│   ├── smart_router.py          # Prompt complexity scorer (fast-tier vs smart-tier)
│   ├── cache.py                 # Exact-match TTL cache & USD savings tracker
│   ├── db.py                    # SQLite audit logger & Per-Agent Budget Guard
│   ├── gateway.py               # LiteLLM Router engine (LB, fallbacks, cost, streaming)
│   └── main.py                  # FastAPI HTTP server & observability endpoints
├── agent_demo/
│   └── langgraph_agent.py       # LangGraph tool-calling ReAct agent using this gateway
├── dashboard/
│   └── app.py                   # Streamlit Playground & Observability Dashboard
├── scripts/
│   └── demo_walkthrough.py      # Runnable 9-step end-to-end feature walkthrough
├── tests/                       # Unit, local Ollama E2E, and live cloud smoke tests
└── docs/                        # Comprehensive Markdown documentation
    ├── architecture.md          # System architecture, sequence diagrams & trade-offs
    ├── features-deep-dive.md    # Feature-by-feature walkthrough & curl/SDK examples
    ├── providers-and-models.md  # Ollama, Groq, OpenAI, and adding Gemini later
    ├── deployment-aws-gcp.md    # Docker, Google Cloud Run, AWS App Runner & ECS Fargate
    ├── testing-and-debugging.md # Debug logs, test strategy & verified results
    └── interview-guide.md       # Elevator pitch, whiteboard flow & tough interview Q&As
```

---

## 📚 Documentation Index

Start here if you want to understand every component in detail or prepare to explain this project in interviews:

1. **[System Architecture (`docs/architecture.md`)](docs/architecture.md)** — Component & sequence diagrams, modularity map, and production trade-offs.
2. **[Features Deep Dive (`docs/features-deep-dive.md`)](docs/features-deep-dive.md)** — Detailed guide to all 9 features with runnable `curl` and OpenAI SDK examples.
3. **[Providers & Models (`docs/providers-and-models.md`)](docs/providers-and-models.md)** — Local Ollama setup, cheapest verified Groq/OpenAI models, and 10-second Gemini activation.
4. **[Deployment Plan: Docker, GCP & AWS (`docs/deployment-aws-gcp.md`)](docs/deployment-aws-gcp.md)** — Containerization + step-by-step hosting plans for Cloud Run, AWS App Runner, ECS Fargate, and EC2.
5. **[Testing & Debug Logging (`docs/testing-and-debugging.md`)](docs/testing-and-debugging.md)** — How to trace requests with `req=gw-...` debug logs and run the test suites.
6. **[Interview Preparation Guide (`docs/interview-guide.md`)](docs/interview-guide.md)** — 30-second pitch, 2-minute architecture walkthrough, and high-frequency Q&As.
