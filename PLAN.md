# Multi-Agent Embedded Auto Underwriting Pipeline — Plan

## Business Scenario
Embedded Auto Insurance at Point-of-Sale for used-car and short-term lease checkout, targeting a `< 10s` real-time checkout SLA.

## Architecture
- **Model Layer (`src/underwriting/models/`):** Adapter Pattern via `LLMModel` protocol (`generate(system_prompt, user_prompt) -> ModelResponse`). Concrete adapters: `AnthropicFoundryModel` (Azure AI Foundry `AnthropicFoundry`, `claude-sonnet-5-5` in low reasoning mode), `FallbackModel`, and `SimulatedLatencyModel`. Designed so additional providers can be added without modifying agent code.
- **Domain Schemas (`src/underwriting/schemas.py`):** Immutable Pydantic v2 models (`frozen=True`) for all stage messages and trace records.
- **Bureau Client (`src/underwriting/bureau.py`):** `BureauClient` protocol + deterministic mock VIN/MVR/Claims provider.
- **Standalone Agents (`src/underwriting/agents/`):** `intake_agent`, `enrichment_agent`, `risk_scoring_agent`, `recommendation_agent` — pure stateless functions, each making an LLM call for its reasoning step.
- **Deterministic Write-Boundary Policy Gate (`src/underwriting/policy.py`):**
  - Auto-`APPROVE`: `risk_score <= 40` and no flags.
  - `REFER_TO_UNDERWRITER`: `41 <= risk_score <= 74`, `vehicle_value > $75,000`, `material_discrepancy == True`, or upstream failure.
  - Auto-`DENY`: `risk_score >= 75`, `license_status == "suspended"`, `dui_count >= 1`, or `title_brand == "salvage"`.
- **SQLite Message-Passing Queue & Tracer (`src/underwriting/queue.py`, `src/underwriting/tracing.py`):** SQLite (WAL mode) used strictly as an immutable append-only persistent message-passing queue (`MessageQueue` protocol) and trace sink (`TraceStore` protocol).
- **Pipeline Orchestrator (`src/underwriting/pipeline.py`):** Explicit message-passing pipeline with retry-with-exponential-backoff and deterministic escalation to `REFER_TO_UNDERWRITER` on unrecoverable errors.
- **Cost/Latency Analytics & Async Load-Testing Harness (`src/underwriting/analytics.py`, `scripts/`):** Real-time (`< 10s`) vs. overnight batch suitability report and approved beyond-the-rubric async concurrency/load test (500+ concurrent requests proving throughput, p50/p95/p99 latency, queue depth, and 0% context bleed).

## Staged Feature-Branch Roadmap
1. `main`: Docs & project config (`PLAN.md`, `STATE_DESIGN.md`, `.gitignore`, `pyproject.toml`, `Dockerfile`, `.dockerignore`, `.env.example`).
2. `feature/model-adapters`: `LLMModel` protocol, `AnthropicFoundryModel`, `FallbackModel`, `SimulatedLatencyModel`, pricing calculator.
3. `feature/standalone-agents`: Schemas, `BureauClient`, 4 standalone LLM agents, deterministic write-boundary policy gate (exact-boundary & adversarial LLM tests).
4. `feature/pipeline-and-tracing`: `SQLiteMessageQueue`, `SQLiteTraceStore`, 2-agent handoff + full 4-agent pipeline, 3 mock applications, cost/latency analyzer.
5. `feature/failure-handling`: Simulated timeout in `risk_scoring_agent`, retry with exponential backoff, deterministic escalation to `REFER_TO_UNDERWRITER`.
6. `feature/load-testing`: Async load-testing harness (500+ concurrent requests, p50/p95/p99 latency, queue depth, 0% context bleed).
7. `feature/ci-pipeline`: GitHub Actions CI workflow + README docs-to-code audit + Docker verification.
