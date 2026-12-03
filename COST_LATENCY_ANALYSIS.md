# Part 4: Cost and Latency Budgeting Analysis

Measured from live Azure AI Foundry (`claude-sonnet-5-5`, low reasoning effort `output_config={"effort": "low"}`) via `scripts/run_pipeline_demo.py` using pricing rates of `$3.00 / 1M` input tokens and `$15.00 / 1M` output tokens.

## Measured Live Results Across 3 Checkout Applications

| Case ID | Outcome | Intake (ms) | Enrichment (ms) | Risk Scoring (ms) | Recommendation (ms) | Total Latency | Total Tokens | Cost / Case | Meets `< 10s` SLA? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `APP-APPROVE-001` | `APPROVE` | 1,315.1 | 1,316.7 | 1,722.6 | 1,641.3 | **5,995.7 ms (6.0s)** | 3,646 | **\$0.019038** | **Yes** |
| `APP-DENY-002` | `DENY` | 1,827.5 | 3,346.0 | 2,333.2 | 3,066.0 | **10,572.8 ms (10.6s)** | 5,390 | **\$0.032202** | **No** |
| `APP-REFER-003` | `REFER_TO_UNDERWRITER` | 1,304.1 | 2,534.1 | 1,965.8 | 2,947.6 | **8,751.7 ms (8.8s)** | 4,811 | **\$0.028965** | **Yes** |
| **Average** | — | **1,482.2** | **2,398.9** | **2,007.2** | **2,551.6** | **8,440.1 ms (8.4s)** | **4,616** | **\$0.026735** | **2 / 3 cases** |

## Unit Economics at Scale
- **Average cost per checkout quote:** **\$0.0267** (~2.7 cents per application).
- **10,000 quotes / month:** **\$267.35 / month** (`$190.38` for clean cases up to `$322.02` for complex denials).
- **100,000 quotes / month (embedded marketplace at 15% quote-to-bind ratio):** **\$2,673.50 / month**, or ~**\$0.18 per bound policy** — highly attractive ROI compared to manual underwriting review costs.

## Real-Time Checkout vs. Overnight Batch Suitability

### 1. Real-Time Point-of-Sale Checkout (`< 10s` SLA): **Conditionally Acceptable — Needs Tail-Latency Guardrails**
- **What works:** Clean `APPROVE` cases finish in **6.0s** and borderline `REFER` cases finish in **8.8s**, both inside the 10s embedded checkout spinner budget.
- **Bottleneck exposed by tracing:** On complex multi-violation cases (`APP-DENY-002`), latency reached **10.6s**, breaching the 10s SLA. Per-agent traces pinpoint the exact causes: `enrichment_agent` (**3,346ms**, 441 output tokens) and `recommendation_agent` (**3,066ms**, 322 output tokens). Furthermore, a single transient timeout retry (Part 5) would push total latency above 12s.
- **Concrete optimizations for strict production real-time SLA:**
  1. Short-circuit obvious hard-deny bureau flags (`license_status == "suspended"`, `dui_count_5yr >= 1`, `title_brand == "salvage"`) immediately after enrichment, saving ~5.4s and ~\$0.019 per hard-deny case.
  2. Tighten output token limits on `enrichment_agent` and `recommendation_agent` (concise bullet fields instead of prose).
  3. Route Stage 1 & Stage 2 to a faster/cheaper model adapter via the existing `LLMModel` protocol.

### 2. Overnight Batch Processing (e.g., Renewal Books): **Highly Suitable**
- At **~8.4s average latency** and **\$0.027 / case**, an overnight batch window (8 hours) with 20 concurrent workers can process **~68,000 cases/night** for ~**\$1,820**, with retries and queue buffering absorbed effortlessly by the SQLite WAL message queue.
