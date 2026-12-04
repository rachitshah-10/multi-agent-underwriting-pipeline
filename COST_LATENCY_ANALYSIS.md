# Part 4: Cost and Latency Budgeting Analysis

Measured from live Azure AI Foundry (`claude-sonnet-5-5`, low reasoning effort `output_config={"effort": "low"}`) via `scripts/run_pipeline_demo.py` using standard API pricing rates of `\$2.00 / 1M` input tokens and `\$10.00 / 1M` output tokens.

## Measured Live Results Across 3 Checkout Applications

| Case ID | Outcome | Intake (ms) | Enrichment (ms) | Risk Scoring (ms) | Recommendation (ms) | Total Latency | Input / Output Tokens | Cost / Case | Meets `< 10s` SLA? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `APP-APPROVE-001` | `APPROVE` | 1,315.1 | 1,316.7 | 1,722.6 | 1,641.3 | **5,995.7 ms (6.0s)** | 2,971 / 675 (3,646) | **\$0.012692** | **Yes** |
| `APP-DENY-002` | `DENY` | 1,827.5 | 3,346.0 | 2,333.2 | 3,066.0 | **10,572.8 ms (10.6s)** | 4,054 / 1,336 (5,390) | **\$0.021468** | **No** |
| `APP-REFER-003` | `REFER_TO_UNDERWRITER` | 1,304.1 | 2,534.1 | 1,965.8 | 2,947.6 | **8,751.7 ms (8.8s)** | 3,600 / 1,211 (4,811) | **\$0.019310** | **Yes** |
| **Average** | — | **1,482.2** | **2,398.9** | **2,007.2** | **2,551.6** | **8,440.1 ms (8.4s)** | **3,542 / 1,074 (4,616)** | **\$0.017823** | **2 / 3 cases** |

## Unit Economics at Scale
- **Average cost per checkout quote:** **\$0.0178** (~1.8 cents per application).
- **10,000 quotes / month:** **\$178.23 / month** (`$126.92` for clean cases up to `$214.68` for complex denials).
- **100,000 quotes / month (embedded marketplace at 15% quote-to-bind ratio):** **\$1,782.30 / month**, or ~**\$0.12 per bound policy** — highly attractive ROI compared to manual underwriting review costs.

## Real-Time Checkout vs. Overnight Batch Suitability

### 1. Real-Time Point-of-Sale Checkout (`< 10s` SLA): **Conditionally Acceptable — Needs Tail-Latency & Timeout Guardrails**
- **Normal-path performance:** Clean `APPROVE` cases finish in **6.0s** and borderline `REFER` cases finish in **8.8s**, both inside the 10s embedded checkout spinner budget.
- **Bottleneck exposed by tracing:** On complex multi-violation cases (`APP-DENY-002`), latency reached **10.6s**, breaching the 10s SLA. Per-agent traces pinpoint the exact causes: `enrichment_agent` (**3,346ms**, 441 output tokens) and `recommendation_agent` (**3,066ms**, 322 output tokens).
- **Timeout & retry tail latency (critical real-time constraint):** `AnthropicFoundryModel.from_env` uses `timeout=15.0s` and `RetryPolicy` defaults to `max_retries=2` with `0.5s` then `1.0s` exponential backoff:
  - **One real timeout followed by recovery:** adds ~15.0s timeout + 0.5s backoff + ~2.0s stage re-run, turning an ~8.4s case into **~26s** (well past the 10s checkout SLA).
  - **Full escalation after persistent timeouts at `risk_scoring_agent`:** 3 × 15.0s + 1.5s backoff ≈ **46.5s in that stage alone**, or roughly **~50s end-to-end** before referring the case to a human underwriter.
- **Concrete optimizations for strict production real-time SLA:**
  1. Lower per-call HTTP timeout to `3.5–4.0s` and cap retries to `max_retries=1` (or switch to a fast backup provider via `FallbackModel`) so worst-case escalation finishes under 12s.
  2. Short-circuit obvious hard-deny bureau flags (`license_status == "suspended"`, `dui_count_5yr >= 1`, `title_brand == "salvage"`) immediately after enrichment, saving ~5.4s per hard-deny case.
  3. Tighten output token limits on `enrichment_agent` and `recommendation_agent` (concise fields instead of verbose prose).

### 2. Overnight Batch Processing (e.g., Renewal Books): **Highly Suitable**
- At **~8.4s average latency** and **\$0.0178 / case**, an overnight batch window (8 hours) with 20 concurrent workers can process **~68,000 cases/night** for ~**\$1,212**, and even ~26–50s timeout/escalation tails are absorbed seamlessly by the SQLite WAL message queue without impacting any waiting user.
