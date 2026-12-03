# Part 1: State and Memory Design

## Business Context
**Embedded Auto Insurance at Point-of-Sale** (used-car marketplaces and short-term car leasing platforms offering an instant insurance add-on at checkout, targeting a `< 10s` real-time checkout SLA).

## Architectural Decision: Explicit Message Passing (NOT Shared State)

We deliberately choose **Explicit Message Passing** over a Shared State Store.

### Why Explicit Message Passing
1. **Zero Context Bleed Under Concurrency:** Concurrent shoppers at checkout never share mutable in-process state. Each agent is a pure, stateless function operating only on the explicit immutable message passed to it.
2. **Strict Responsibility Boundaries (SRP & ISP):** Each stage receives only the typed DTO(s) it requires and emits a brand-new immutable DTO. No agent can overwrite or mutate an upstream stage's message.
3. **Scalability & Event-Driven Readiness:** Every stage-to-stage handoff is a serializable JSON message that flows through a durable queue.

### Role of SQLite (WAL Mode): Persistent Message-Passing Queue Layer Only
SQLite is **not** a shared memory state store. It is used strictly as:
1. **Immutable Message-Passing Queue (`message_queue` table behind `MessageQueue` protocol):** Pretends to be a durable broker between pipeline stages (`intake_done` -> `enrichment_done` -> `risk_scored` -> `decision_ready`) purely for persistence and scalability.
   - **Immutability invariant:** Once a message row is inserted (`enqueue`), its payload is **never modified**. No agent ever updates an existing message row or reads from SQLite as shared memory.
   - **Zero agent DB coupling:** Agent functions never import `sqlite3` or touch any queue table; the orchestrator handles enqueue/dequeue and hands deserialized immutable messages to each agent.
2. **Append-Only Trace & Audit Sink (`trace_steps` table behind `TraceStore` protocol):** Records per-step `case_id`, `step`, `agent`, `input_json`, `output_json`, `duration_ms`, `input_tokens`, `output_tokens`, `cost_usd`, `retries`, `error`, `queue_depth`, and `timestamp`.

### Short-Term vs. Long-Term Memory
- **Short-Term (Working) Memory:** Request-scoped immutable Pydantic messages for one `case_id`, discarded from process memory once checkout finishes.
- **Long-Term (Persistent) Memory:** Immutable queued messages and append-only traces in SQLite for regulatory auditability, human underwriter review on `REFER_TO_UNDERWRITER`, and cost/latency analytics.

---

## Agent Data Contracts

| Stage | Agent Function | Explicit Input Message | Immutable Output Message |
| :--- | :--- | :--- | :--- |
| **1** | `intake_agent(raw_app, model)` | `RawApplication`: structured buyer/lease/VIN checkout fields + vehicle listing text + buyer stated usage | `IntakeRecord`: normalized driver/vehicle/term fields + LLM-extracted signals (`intended_use`, `aftermarket_mods`, `unlisted_drivers_mentioned`, `missing_fields`, `intake_notes`) |
| **2** | `enrichment_agent(intake, bureau_client, model)` | `IntakeRecord` | `EnrichmentRecord`: VIN valuation/title brand/theft tier, MVR status/violations/DUIs, prior claims/credit tier + LLM reconciliation (`material_discrepancy`, `discrepancy_details`, `enrichment_summary`) |
| **3** | `risk_scoring_agent(intake, enrichment, model)` | `IntakeRecord` + `EnrichmentRecord` | `RiskAssessment`: `risk_score` (`0-100`), `risk_tier`, itemized `risk_factors`, concise `reasoning` |
| **4** | `recommendation_agent(intake, enrichment, risk, model)` | `IntakeRecord` + `EnrichmentRecord` + `RiskAssessment` | `UnderwritingDecision`: policy-gated `decision` (`APPROVE` / `DENY` / `REFER_TO_UNDERWRITER`), `confidence`, `customer_message`, `underwriter_notes`, `policy_overrides` |
