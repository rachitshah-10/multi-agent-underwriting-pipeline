# Multi-Agent Embedded Auto Underwriting Pipeline

A 4-agent insurance underwriting pipeline for **Embedded Auto Insurance at Point-of-Sale** (used-car marketplaces and short-term lease checkout), built with strict explicit message passing over a persistent SQLite (WAL) queue layer, the Adapter Pattern for AI model calls, deterministic write-boundary policy enforcement, structured tracing, retry-then-escalate failure handling, and an async load-testing harness.

## Architecture Overview
- **State & Memory ([STATE_DESIGN.md](STATE_DESIGN.md)):** Pure **Explicit Message Passing** — each agent is a stateless function accepting immutable Pydantic DTOs. SQLite (WAL mode) acts strictly as an immutable append-only persistent message-passing queue (`src/underwriting/queue.py`) and append-only trace store (`src/underwriting/tracing.py`), never as shared mutable state.
- **Model Adapter Pattern (`src/underwriting/models/`):** Provider-agnostic `LLMModel` protocol with `AnthropicFoundryModel` (Azure AI Foundry `claude-sonnet-5-5` in low reasoning mode via `output_config={"effort": "low"}`), `FallbackModel`, and `SimulatedLatencyModel`.
- **4 Standalone LLM Agents (`src/underwriting/agents/`):**
  1. `intake_agent` — normalizes checkout submission and extracts underwriting signals from vehicle listing & buyer usage text.
  2. `enrichment_agent` — fetches external VIN/MVR/prior-claims records via `BureauClient` and reconciles discrepancies.
  3. `risk_scoring_agent` — computes `0-100` risk score, risk tier, itemized factors, and reasoning.
  4. `recommendation_agent` — drafts `APPROVE` / `DENY` / `REFER_TO_UNDERWRITER` and passes output through the deterministic write-boundary policy gate (`src/underwriting/policy.py`).
- **Deterministic Policy Guardrails (`src/underwriting/policy.py`, verified in `tests/test_policy.py` & `tests/test_agents.py`):**
  - Hard `DENY` when `risk_score >= 75`, `license_status == "suspended"`, `dui_count_5yr >= 1`, or `title_brand == "salvage"`.
  - Hard `REFER_TO_UNDERWRITER` when `41 <= risk_score <= 74`, `vehicle_value_usd > 75_000.0`, `material_discrepancy == True`, or `missing_fields` is non-empty (blocking LLM `APPROVE`).
  - `APPROVE` permitted only when `risk_score <= 40` and no deny or referral triggers fire; unsupported LLM `DENY` without a hard deny trigger is routed to `REFER_TO_UNDERWRITER`, and any override replaces `customer_message` and sets `confidence = 1.0` for self-consistency.
- **Failure Handling & Idempotency (`src/underwriting/resilience.py` & `src/underwriting/pipeline.py`, verified in `tests/test_failure_handling.py` & `tests/test_pipeline.py`):**
  - Retries transient errors (`TimeoutError`, `ModelUnavailable`) and malformed LLM responses (`ValueError`, `KeyError`, `TypeError`, `ValidationError`) with exponential backoff (`max_retries=2`, `base_backoff_s * 2**attempt`).
  - When retries are exhausted, logs the failed stage's retry count and error plus a dedicated `step="escalation"` (`agent="escalation_handler"`) trace entry in `SQLiteTraceStore`, skips downstream agents, and deterministically escalates to `REFER_TO_UNDERWRITER`.
  - Repeat `run()` calls with an already-finalized `case_id` return the persisted immutable decision without invoking any LLM or duplicating queued messages.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # add your Azure Foundry API key
```

### Run Tests & Linter
```bash
ruff check src tests scripts
pytest -m "not slow" -v      # 124 fast AAA unit/boundary/adversarial tests
pytest -m slow -v -rs        # 6 live Azure Foundry tests (requires API key in .env)
```

### Run Demos & Benchmarks
```bash
python scripts/run_pipeline_demo.py                     # Part 3 & 4: 3 live cases + traces + SLA
python scripts/run_failure_demo.py                      # Part 5: timeout -> retry -> escalate
python scripts/run_load_test.py --requests 500 --concurrency 50  # Async WAL queue load test
```

### Run in Docker
```bash
docker build -t underwriting-pipeline .
docker run --rm underwriting-pipeline
```

## Cost & Latency Summary
See [COST_LATENCY_ANALYSIS.md](COST_LATENCY_ANALYSIS.md) for the full live Azure Foundry breakdown across all 3 mock applications (average **8.4s** total latency, **\$0.0178 / case** at \$2/\$10 per 1M tokens).
