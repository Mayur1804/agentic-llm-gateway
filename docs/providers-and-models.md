# Providers, Cheapest Models & Adding Gemini

This gateway is provider-agnostic and activates providers **dynamically** at startup based on your `.env` keys and `GATEWAY_MODE`.

---

## 1. Gateway Modes (`GATEWAY_MODE`)

Set `GATEWAY_MODE` in `.env` (or as an environment variable) to control which backends are registered into `litellm.Router`:

| Mode | Active Backends | Best Used For |
| :--- | :--- | :--- |
| `local` | Ollama (`qwen2.5:3b`) only | **\$0 development, debugging, unit/E2E tests, offline demos** |
| `hybrid` *(default)* | Cloud providers (Groq, OpenAI, Gemini) + Ollama as `local-tier` safety fallback | **Portfolio live demos & local-to-cloud failover** |
| `cloud` | Cloud providers only (Groq, OpenAI, Gemini) | **Production Docker / AWS / GCP hosting** |

---

## 2. Configured Models & Pricing Strategy

All cloud models were verified directly against each provider's live `/v1/models` endpoint to use the **cheapest active production models** while keeping responses fast and accurate:

| Provider | Tier | Model ID (LiteLLM Format) | Approx. Cost (per 1M tokens) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Ollama** | `local-tier` | `ollama_chat/qwen2.5:3b` | **\$0.00 / \$0.00** | 3B parameter model (~1.9 GB), runs cleanly on 4 vCPU / 15 GB RAM, supports chat + tool calling |
| **Groq** | `fast-tier`, `groq-tier` | `groq/openai/gpt-oss-20b` | \$0.17 in / \$0.36 out | Ultra-fast (~1,000 tokens/sec) |
| **Groq** | `smart-tier`, `groq-smart` | `groq/openai/gpt-oss-120b` | \$0.33 in / \$0.71 out | Stronger reasoning & coding (~500 tokens/sec) |
| **OpenAI** | `fast-tier`, `openai-tier` | `openai/gpt-6-luna` | \$0.10 in / \$0.50 out | OpenAI's cheapest active flagship mini model |
| **OpenAI** | `smart-tier`, `openai-smart` | `openai/gpt-4o-mini` | \$0.15 in / \$0.60 out | Reliable tool calling & Chat Completions |
| **Gemini** | `fast-tier`, `gemini-tier` | `gemini/gemini-2.5-flash` | \$0.15 in / \$0.60 out | Pre-wired; auto-enables when `GEMINI_API_KEY` is added |
| **Gemini** | `smart-tier` | `gemini/gemini-2.5-pro` | \$1.25 in / \$10.00 out | Pre-wired; auto-enables when `GEMINI_API_KEY` is added |

---

## 3. Running Local Ollama (`qwen2.5:3b`)

### Option A: Docker (Zero Local Install)
```bash
docker run -d --name ollama -p 11434:11434 -v ollama_data:/root/.ollama ollama/ollama:latest
docker exec ollama ollama pull qwen2.5:3b
```

### Option B: Native Ollama Install (macOS / Linux / Windows)
```bash
ollama serve
ollama pull qwen2.5:3b
```

Verify Ollama is reachable:
```bash
curl http://localhost:11434/api/tags
```

---

## 4. How to Enable Google Gemini Later (10 Seconds, Zero Code Changes)

Gemini is **already wired** into `config.yaml` and `app/gateway.py`. Whenever you're ready to activate it:

1. Generate an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Open your local `.env` file and paste the key:
   ```env
   GEMINI_API_KEY=AIzaSy...your-key-here...
   ```
3. Restart the FastAPI gateway (`uvicorn app.main:app --port 8000`).
4. Verify Gemini joined the router by calling `GET /health`:
   ```bash
   curl -s http://localhost:8000/health | jq .active_tiers
   ```
   You will immediately see `gemini/gemini-2.5-flash` inside `fast-tier` & `gemini-tier`, and `gemini/gemini-2.5-pro` inside `smart-tier`!
