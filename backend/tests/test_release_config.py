"""Static validation of release configs (Docker Compose, Dockerfiles, Nginx, CI, env handling)."""

from __future__ import annotations

from pathlib import Path

import yaml

from app.config import Settings

REPO = Path(__file__).resolve().parents[2]


def test_compose_yaml_structure():
    data = yaml.safe_load((REPO / "compose.yaml").read_text(encoding="utf-8"))
    assert "services" in data and "volumes" in data
    services = data["services"]
    assert {"backend", "frontend"} <= set(services)
    backend = services["backend"]
    assert "copilot_data:/app/data" in backend["volumes"]
    assert "healthcheck" in backend
    assert "host.docker.internal:host-gateway" in backend.get("extra_hosts", [])
    frontend = services["frontend"]
    assert frontend["depends_on"]["backend"]["condition"] == "service_healthy"
    assert "healthcheck" in frontend


def test_ci_workflow_valid_yaml():
    ci = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "jobs" in ci
    assert {"backend", "frontend", "integration"} <= set(ci["jobs"])
    # Ensure CI excludes live_llm tests
    backend_steps = " ".join(str(s.get("run", "")) for s in ci["jobs"]["backend"]["steps"])
    assert "not live_llm" in backend_steps
    assert "ruff check" in backend_steps
    frontend_steps = " ".join(str(s.get("run", "")) for s in ci["jobs"]["frontend"]["steps"])
    assert "npm ci" in frontend_steps and "npm test" in frontend_steps and "npm run build" in frontend_steps


def test_dockerfiles_and_nginx_security_and_sse():
    be = (REPO / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in be
    assert "HEALTHCHECK" in be
    assert "requirements.txt" in be and "requirements.lock" not in be
    assert "libgomp1" in be

    fe = (REPO / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "npm ci" in fe and "npm run build" in fe
    assert 'VITE_API_BASE=""' in fe
    assert "nginx" in fe and "HEALTHCHECK" in fe

    nginx = (REPO / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    assert "proxy_pass http://backend:8000;" in nginx
    assert "proxy_buffering off;" in nginx
    assert "client_max_body_size 64m;" in nginx


def test_empty_env_vars_normalise_to_none():
    s = Settings(
        llm_api_key="",
        llm_base_url="   ",
        llm_reasoning_effort="",
        embedding_api_key="",
        embedding_base_url="",
        _env_file=None,
    )
    assert s.llm_api_key is None
    assert s.llm_base_url is None
    assert s.llm_reasoning_effort is None
    assert s.embedding_api_key is None
    assert s.embedding_base_url is None
