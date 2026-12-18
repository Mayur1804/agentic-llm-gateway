# Interview Preparation Guide — Explaining This Project

This cheat-sheet helps you pitch and defend the **Agentic LLM Gateway** confidently in **AI Engineer (GenAI & Agentic AI)** interviews.

---

## 1. 30-Second Elevator Pitch

> *"In Agentic AI systems, a single user task can trigger 10 to 30 LLM calls across reasoning, tool calling, and summarization steps. If a provider rate-limits mid-loop, the agent crashes; if a loop gets stuck, it drains API credits; and if user prompts contain PII, sensitive data leaks to third-party APIs. I built an OpenAI-compatible **Agentic LLM Gateway** using FastAPI and LiteLLM that sits between LangGraph agents and multiple providers (Ollama, Groq, OpenAI, Gemini)—providing smart complexity routing, load balancing, automatic failover, response caching, PII & prompt-injection guardrails, per-agent budget caps, and real-time cost observability."*

---

## 2. 2-Minute Architecture Walkthrough (Whiteboard Flow)

Walk the interviewer through the 6 pipeline stages in order:
1. **Ingress (`/v1/chat/completions`):** Standard OpenAI API contract—any LangChain/LangGraph agent connects just by changing `base_url` and passing `x-agent-id` / `x-session-id` headers.
2. **Input Guardrails (`app/guardrails.py`):** Deterministic regex layer (<1 ms) blocks prompt injections (`HTTP 400`) and masks emails, phones, SSNs, credit cards, and API keys *before* prompts leave our perimeter.
3. **Per-Agent Budget Guard (`app/db.py`):** Sums historical spend for `x-agent-id` against its cap; stops runaway agent loops immediately with `HTTP 429`.
4. **Smart Query Router (`app/smart_router.py`):** For `model="auto"`, scores prompt complexity (code blocks, tool definitions, reasoning keywords, length, conversation depth) to route simple steps to `fast-tier` and complex reasoning/tool steps to `smart-tier`.
5. **Exact-Match TTL Cache (`app/cache.py`):** Canonical SHA-256 lookup returns repeated prompts in <2 ms at `$0` cost and logs `estimated_savings_usd`.
6. **LiteLLM Router (`app/gateway.py`):** Load balances across active provider deployments and handles automatic retries + cross-provider failovers (e.g., Groq → OpenAI → Local Ollama), then computes USD cost and persists the full trace to SQLite.

---

## 3. High-Frequency Interview Questions & Crisp Answers

### Q1: Why did you use LiteLLM instead of building HTTP clients for every provider from scratch?
- **Answer:** Provider APIs change frequently (request schemas, streaming deltas, tool-call formats, pricing tables). Using `litellm.Router` as the translation & load-balancing engine let me focus engineering effort on **architecture, governance, guardrails, per-agent budget protection, smart routing, observability, and LangGraph integration**—the exact layers AI Engineers own in production.

### Q2: How is an LLM Gateway different for Agentic AI compared to a normal chatbot?
- **Answer:** Three big differences:
  1. **Multi-step reliability:** A single `429` error during step 6 of a ReAct loop ruins the whole run; automatic failover keeps the agent alive.
  2. **Cost & runaway loop protection:** Agents loop autonomously, so per-agent budget caps (`x-agent-id`) and caching repetitive tool-planning prompts are critical.
  3. **Heterogeneous step complexity:** Agents can route simple formatting/classification steps to cheap fast models while reserving stronger models for tool selection and complex planning.

### Q3: How do you handle streaming (`stream=True`) with Guardrails, Caching, and Fallbacks?
- **Answer:**
  - **Guardrails & Budgets:** Run in `_run_preflight()` *before* returning `StreamingResponse`, so blocked requests still get clean HTTP `400`/`429` JSON responses.
  - **Caching:** Exact-match caching is bypassed for streaming (`stream=True`) and high-temperature (`>0.7`) requests to avoid breaking incremental token delivery or creative randomness.
  - **Mid-stream failure trade-off:** Failover works seamlessly *before* the first token is sent; once SSE chunks start streaming to the client, you cannot silently switch providers mid-sentence without confusing the client—in production you either emit an SSE error event or let the client retry with idempotency.

### Q4: Your guardrails use regex today. What are the limitations and how would you scale them?
- **Answer:** Regex is ultra-fast (<1 ms) and deterministic for structured PII (emails, keys, SSNs, cards) and known injection signatures, with zero false-negative surprises on exact formats. However, it won't catch unstructured PII (like names/addresses) or subtle paraphrased jailbreaks. The production upgrade path is a **two-stage funnel**: keep this <1 ms regex layer as Stage 1, and add **Microsoft Presidio (NER)** + a lightweight safety classifier like **Llama Prompt Guard 2** (which Groq already hosts at \$0.03/1M tokens!) as Stage 2.

### Q5: How would you upgrade exact-match caching to Semantic Caching?
- **Answer:** Compute a lightweight local embedding (e.g., `fastembed` / `bge-small-en`) of the sanitized user prompt, query a vector store (RedisVL / Qdrant / `pgvector`) with a high cosine-similarity threshold (e.g., `≥ 0.95`), and return the cached answer on a semantic hit. Important caveat: **never** apply loose semantic caching to stateful multi-turn agent tool calls where small parameter changes (like a different invoice ID or number) require a completely different answer—scope semantic caching to single-turn FAQs or read-only lookups!

### Q6: How would you scale this gateway from 1 container to 1,000 requests/second?
- **Answer:**
  1. Run stateless FastAPI replicas horizontally behind an ALB (AWS ECS Fargate) or Google Cloud Run.
  2. Replace in-memory `ResponseCache` with **Redis** so all replicas share cache hits and atomic sliding-window RPM/TPM rate limits.
  3. Replace SQLite with **PostgreSQL** (and push request log writes to a background queue like Redis Streams / SQS so DB I/O never adds latency to the hot path).
  4. Use Redis atomic `INCRBYFLOAT` counters for real-time cross-replica agent budget checks.

### Q7: How did you verify it actually works without burning through API credits?
- **Answer:** I designed a `GATEWAY_MODE` switch (`local`, `hybrid`, `cloud`). All development, unit tests, E2E integration tests, and LangGraph agent demos run at **\$0 cost** against a containerized **Ollama `qwen2.5:3b`** model. Once every local check passed, I queried the free `/v1/models` APIs on Groq and OpenAI to select the cheapest active models (`openai/gpt-oss-20b` and `gpt-6-luna`) and ran a minimal live verification suite costing less than `\$0.001` total.
