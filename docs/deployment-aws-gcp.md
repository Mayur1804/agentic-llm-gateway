# Deployment Guide: Docker, GCP & AWS Hosting Plan

This document provides a complete, step-by-step plan to containerize the **Agentic LLM Gateway** with Docker and deploy it cleanly to **Google Cloud Platform (GCP)** or **Amazon Web Services (AWS)**.

---

## 1. Container Deployment (Local & Self-Hosted Docker)

The repository includes a hardened, non-root `Dockerfile` (Python 3.12-slim + healthcheck) and `docker-compose.yml` running both the **FastAPI Gateway (`:8000`)** and the **Streamlit Dashboard (`:8501`)**.

### Build & Run Locally (Cloud or Hybrid Mode)
```bash
# Ensure your .env has GROQ_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY
docker compose up --build
```
- **Gateway API:** `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`)
- **Observability Dashboard:** `http://localhost:8501`

### Build & Run 100% Free Offline (Bundled Ollama Profile)
```bash
docker compose --profile local-ollama up --build -d
docker exec agentic-llm-ollama ollama pull qwen2.5:3b
```

---

## 2. Cloud Hosting Comparison (Portfolio vs. Production)

| Platform | Service | Estimated Monthly Cost (Portfolio) | Setup Effort | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **GCP** *(Recommended)* | **Cloud Run** (2 containers or Gateway + Streamlit) | **\$0–\$2/mo** (generous free tier + scale-to-zero) | Low (~10 min) | Live portfolio demos with HTTPS out-of-the-box |
| **AWS** | **AWS App Runner** | **\$5–\$15/mo** (pauses when idle) | Low (~15 min) | Simplest managed container hosting on AWS |
| **AWS** | **ECS Fargate + ALB** | **\$25–\$45/mo** (ALB + 24/7 tasks) | Medium (~30 min) | Production-grade enterprise AWS architecture |
| **AWS / GCP** | **Single VM** (`t3.small` / `e2-medium` + Docker Compose) | **\$10–\$20/mo** (or free tier `e2-micro` / `t2.micro` without Ollama) | Low–Medium | Running Gateway + Dashboard + SQLite together cheaply |

> **Important Cloud Mode Setting:** In serverless cloud hosting (Cloud Run / App Runner / Fargate), set `GATEWAY_MODE=cloud` so the router skips local Ollama and routes purely across Groq, OpenAI, and Gemini.

---

## 3. Option A — Hosting on Google Cloud Run (Recommended for Portfolio)

Google Cloud Run scales to zero when nobody is viewing your portfolio, gives you an automatic `https://*.run.app` TLS URL, and integrates natively with **Google Secret Manager**.

### Step-by-Step GCP Deployment
```bash
# 1. Set project and region
export PROJECT_ID="your-gcp-project-id"
export REGION="asia-south1"   # Mumbai (or us-central1)
gcloud config set project "$PROJECT_ID"

# 2. Enable required APIs
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com cloudbuild.googleapis.com

# 3. Create Artifact Registry repo for Docker images
gcloud artifacts repositories create llm-gateway-repo \
  --repository-format=docker \
  --location="$REGION"

# 4. Store API keys securely in Secret Manager (NEVER bake into Docker images!)
printf "%s" "$GROQ_API_KEY" | gcloud secrets create GROQ_API_KEY --data-file=-
printf "%s" "$OPENAI_API_KEY" | gcloud secrets create OPENAI_API_KEY --data-file=-
printf "%s" "$GEMINI_API_KEY" | gcloud secrets create GEMINI_API_KEY --data-file=-

# 5. Build and push container image via Cloud Build
gcloud builds submit \
  --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/llm-gateway-repo/gateway:v1"

# 6. Deploy the FastAPI Gateway to Cloud Run
gcloud run deploy agentic-llm-gateway \
  --image "${REGION}-docker.pkg.dev/${PROJECT_ID}/llm-gateway-repo/gateway:v1" \
  --region "$REGION" \
  --port 8000 \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 5 \
  --allow-unauthenticated \
  --set-env-vars "GATEWAY_MODE=cloud,LOG_LEVEL=INFO,DEFAULT_AGENT_BUDGET_USD=0.10" \
  --set-secrets "GROQ_API_KEY=GROQ_API_KEY:latest,OPENAI_API_KEY=OPENAI_API_KEY:latest,GEMINI_API_KEY=GEMINI_API_KEY:latest"

# 7. (Optional) Deploy the Streamlit Dashboard pointing at the Cloud Run Gateway URL
GATEWAY_URL=$(gcloud run services describe agentic-llm-gateway --region "$REGION" --format 'value(status.url)')
gcloud run deploy agentic-llm-dashboard \
  --image "${REGION}-docker.pkg.dev/${PROJECT_ID}/llm-gateway-repo/gateway:v1" \
  --region "$REGION" \
  --port 8501 \
  --memory 1Gi \
  --allow-unauthenticated \
  --command "streamlit" \
  --args "run,dashboard/app.py,--server.port=8501,--server.address=0.0.0.0,--server.headless=true" \
  --set-env-vars "GATEWAY_URL=${GATEWAY_URL}"
```

### GCP Production Upgrade Path
- **Database:** Replace ephemeral SQLite (`gateway_logs.db`) with **Cloud SQL (PostgreSQL)** or **Firestore** so logs & budgets survive container restarts and multiple replicas.
- **Cache:** Replace in-memory `ResponseCache` with **Memorystore for Redis** so all Cloud Run instances share one cache + atomic rate limits.

---

## 4. Option B — Hosting on AWS (App Runner or ECS Fargate)

### Architecture Diagram (Production AWS ECS Fargate)

```mermaid
flowchart LR
    Users["Clients / LangGraph Agents"] --> ALB["Application Load Balancer\n(HTTPS / ACM Certificate)"]
    ALB --> ECS["ECS Fargate Service\n(FastAPI Gateway Tasks :8000)"]
    ALB --> UI["ECS Fargate Service\n(Streamlit Dashboard :8501)"]
    ECS --> SM["AWS Secrets Manager\n(GROQ / OPENAI / GEMINI Keys)"]
    ECS --> REDIS["ElastiCache Redis\n(Shared Cache & Rate Limits)"]
    ECS --> RDS["Amazon RDS PostgreSQL\n(Audit Logs & Agent Budgets)"]
    ECS --> CW["CloudWatch Logs & Metrics"]
```

### Step-by-Step AWS Push to ECR + Deploy on App Runner (Fastest Path)
```bash
# 1. Configure AWS account & region
export AWS_REGION="ap-south-1"   # Mumbai (or us-east-1)
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/agentic-llm-gateway"

# 2. Create ECR repository and log in
aws ecr create-repository --repository-name agentic-llm-gateway --region "$AWS_REGION"
aws ecr get-login-password --region "$AWS_REGION" | \
  docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

# 3. Build, tag, and push Docker image
docker build -t agentic-llm-gateway:v1 .
docker tag agentic-llm-gateway:v1 "${ECR_URI}:v1"
docker push "${ECR_URI}:v1"

# 4. Store API keys in AWS Secrets Manager
aws secretsmanager create-secret --name llm-gateway/groq-key --secret-string "$GROQ_API_KEY"
aws secretsmanager create-secret --name llm-gateway/openai-key --secret-string "$OPENAI_API_KEY"
aws secretsmanager create-secret --name llm-gateway/gemini-key --secret-string "$GEMINI_API_KEY"
```

5. **Launch via AWS App Runner (Console or CLI):**
   - Source: Container registry → Amazon ECR → `${ECR_URI}:v1`
   - Port: `8000`
   - Health check path: `/health`
   - Environment variables: `GATEWAY_MODE=cloud`, `LOG_LEVEL=INFO`
   - Runtime secrets: link the 3 AWS Secrets Manager ARNs above (`GROQ_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) using an App Runner Instance Role with `secretsmanager:GetSecretValue`.

6. **Alternative — Budget AWS EC2 / GCP Compute Engine (`docker compose`):**
   - Provision a small Linux VM (`t3.small` or `e2-medium`), install Docker + Docker Compose, clone this repo, create `.env`, run `docker compose up -d --build`, and front ports `8000`/`8501` with **Caddy** (automatic Let's Encrypt HTTPS).

---

## 5. Production Hardening Checklist

Before exposing your deployed gateway publicly on AWS or GCP:
- [ ] Require `Authorization: Bearer <GATEWAY_API_KEY>` validation on `/v1/*` and `/admin/*` endpoints (rotate keys regularly).
- [ ] Restrict CORS `allow_origins` in `app/main.py` to your dashboard/app domains instead of `"*"`.
- [ ] Move SQLite → managed **PostgreSQL** and in-memory cache → managed **Redis** when scaling beyond 1 replica.
- [ ] Set provider-level monthly spend caps in the Groq, OpenAI, and Google AI dashboards as a second line of defense.
- [ ] Enable structured JSON log shipping to **CloudWatch** (AWS) or **Cloud Logging** (GCP) and alert on spikes in `fallback_rate_pct` or `guardrail_blocks`.
