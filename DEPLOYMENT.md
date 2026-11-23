# Deployment Guide — Financial Research Copilot

This guide covers running **Financial Research Copilot** with Docker Compose locally and outlines a clean optional path for cloud deployment.

> **Verification note:** In the local Windows build environment where Phase 3 was authored, Docker Engine was not installed, so `docker compose up --build` could not be executed locally. All Dockerfiles, `nginx.conf`, and `compose.yaml` were statically validated (YAML schema, Nginx directives, Linux-only dependencies, and Windows-guarded ONNX code) and wired into `.github/workflows/ci.yml` (`integration` job) for automated build, smoke, and volume-persistence verification on Ubuntu runners.

---

## 1. Local Container Deployment (Docker Compose)

### Prerequisites

- Docker Engine 24+ and Docker Compose v2 (`docker compose version`)
- Optional: an LLM API key (OpenAI / Gemini / DeepSeek) **or** a host-installed [Ollama](https://ollama.com) instance

### Quick Start

1. Create a root `.env` file from the template (never commit `.env`):

   ```bash
   cp .env.example .env
   ```

2. Edit `.env` to pick your LLM mode (default is no-key `extractive` mode so the stack works immediately without credentials).

3. Build and start the stack:

   ```bash
   docker compose up --build -d
   docker compose ps
   ```

4. Open the dashboard at **http://localhost:8080** (override port via `FRONTEND_PORT` in `.env`).
   - Nginx serves the production React SPA on port `80` (mapped to `8080`) and reverse-proxies all `/api/*` traffic—including SSE streaming on `/api/agent/stream` with `proxy_buffering off`—to `http://backend:8000`.
   - Browser code uses relative `/api/*` paths (`VITE_API_BASE=""`), so no `localhost` URLs are baked into the frontend bundle.
   - FastAPI docs remain accessible directly at `http://localhost:8000/docs` (or restrict port 8000 to internal Docker networking in production).

5. Shut down (preserving uploaded PDFs, SQLite database, and cached embedding models):

   ```bash
   docker compose down
   ```

   To also remove persistent data volumes:

   ```bash
   docker compose down -v
   ```

---

## 2. Persistent Storage & Data Survival

`compose.yaml` mounts a named Docker volume (`copilot_data` → `/app/data`) into the backend container:

| Path inside container | Contents |
|---|---|
| `/app/data/copilot.sqlite3` | SQLite metadata, chunks, FTS5 lexical index, float32 embedding vectors |
| `/app/data/uploads/*.pdf` | Uploaded annual reports (server-generated filenames) |
| `/app/data/models/` | Local `fastembed` ONNX model cache (`BAAI/bge-small-en-v1.5`, ~130 MB, downloaded once on first indexing—never baked into the image) |

### Verifying Persistence

```bash
# 1. Upload a PDF via http://localhost:8080 and wait for "Indexed"
# 2. Recreate containers without -v
docker compose down
docker compose up -d
# 3. Confirm previously uploaded documents remain "Indexed"
curl -s http://localhost:8080/api/documents
```

---

## 3. Connecting Containers to a Host-Installed Ollama Service

Do not bundle multi-GB LLM weights inside the application image. Instead, run Ollama on the host and point the backend container to it via `host.docker.internal`:

1. Pull and create the 8K-context model profile on the host:

   ```bash
   ollama pull qwen3:8b
   ollama create qwen3-8b-8k -f ollama/Modelfile.qwen3-8b-8k
   ```

2. Ensure Ollama listens on the host interface reachable by containers:
   - **Windows (Docker Desktop):** Set system/user environment variable `OLLAMA_HOST=0.0.0.0:11434` and restart Ollama. Docker Desktop resolves `host.docker.internal` automatically.
   - **macOS (Docker Desktop):** Run `launchctl setenv OLLAMA_HOST "0.0.0.0:11434"` and restart Ollama. Docker Desktop resolves `host.docker.internal` automatically.
   - **Linux (Docker Engine):** Configure Ollama systemd service with `Environment="OLLAMA_HOST=0.0.0.0:11434"` (or bind to the Docker bridge IP, e.g. `172.17.0.1:11434` and allow port `11434` from `docker0` in UFW/firewalld). `compose.yaml` includes `extra_hosts: ["host.docker.internal:host-gateway"]` so `host.docker.internal` resolves on Linux as well.

3. Set in `.env`:

   ```ini
   LLM_PROVIDER=openai
   LLM_MODEL=qwen3-8b-8k
   LLM_BASE_URL=http://host.docker.internal:11434/v1
   LLM_REASONING_EFFORT=none
   ```

4. Recreate the backend container:

   ```bash
   docker compose up -d backend
   ```

---

## 4. Linux Container Compatibility Notes

- **ONNX Runtime / Windows workaround:** `backend/app/__init__.py` guards its `msvcp140.dll` preload with `if _sys.platform == "win32":`, so it is a complete no-op on Linux. `backend/app/retrieval/embeddings.py` runs a plain `import onnxruntime` subprocess probe on Linux and installs `libgomp1` in `backend/Dockerfile` so `onnxruntime` loads cleanly on `python:3.11-slim`.
- **Cross-platform dependencies:** `backend/Dockerfile` installs `backend/requirements.txt` (cross-platform runtime packages only, no `pytest`/`ruff` dev tools and no Windows-only `win32_setctime`).

---

## 5. Optional Cloud Deployment Path

For a small public demo or single-team deployment (not required for local release):

1. **Single-VM Docker Compose (simplest, keeps SQLite + volume):**
   - Provision a Linux VM (2+ vCPU, 4+ GB RAM, e.g. Hetzner / DigitalOcean / AWS EC2 / GCP Compute Engine).
   - Place Caddy or Traefik in front of port `8080` for automatic TLS (HTTPS), set `CORS_ORIGINS=https://your-domain.example`, and remove the public `8000:8000` port binding in `compose.yaml`.
   - Configure a hosted OpenAI-compatible provider (`LLM_PROVIDER=openai`, `LLM_API_KEY=...`) via host secrets—never commit keys.
2. **Managed Container Services (Cloud Run / Fly.io / Render):**
   - Attach a persistent disk mounted at `/app/data` (or migrate SQLite + local embeddings to Postgres + `pgvector` and object storage such as S3/GCS if scaling horizontally beyond one replica; see [ROADMAP.md](ROADMAP.md)).
   - Add authentication (reverse-proxy basic auth / OAuth2 Proxy / JWT) before exposing uploads on the public internet.
   - **Licensing reminder:** PyMuPDF is licensed under **AGPL-3.0** (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); publicly hosted network services using AGPL software must either provide source access under AGPL or replace PyMuPDF / obtain a commercial Artifex license.
