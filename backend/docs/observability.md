# Agam 2.0 Agentic Architecture — Observability & Tracing Guide

This guide explains how platform administrators and engineers monitor, trace, and audit the agentic AI pipelines using **Langfuse**.

---

## 1. Architecture Overview

Every node execution within Agam 2.0 LangGraph agent graphs (Phase 1 Due-Diligence & Phase 2 Verification) is decorated with `@traced_node`. This decorator automatically records:
- **Node Name**: The exact step identifier (e.g. `extract_defects`, `classify_severity`, `verify_classifications`, `cross_reference_photos`, `estimate_costs`, `synthesize_report`, `compare_claims`).
- **Trace ID**: Mapped directly to `document_id` or `property_id`.
- **Inputs & Outputs**: Truncated payloads and Pydantic validated output models.
- **Step Latency**: Wall-clock execution time per node in seconds.
- **Retry Events**: Loopback attempts when `verify_classifications` confidence drops below 0.70.

---

## 2. Environment Configuration

To enable live cloud or self-hosted Langfuse tracing, set the following environment variables in `backend/.env`:

```env
LANGFUSE_HOST=https://cloud.langfuse.com
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
```

*Note: If these keys are not set, `@traced_node` runs in passive mode without throwing exceptions or blocking graph execution.*

---

## 3. Looking Up Traces for Disputes & Audits

When a seller or buyer disputes an AI Due-Diligence Report or an Anti-Fraud Moderation Flag, follow these steps to locate the exact trace log:

### Step 1: Obtain Target Identifiers
- **Document ID**: Unique integer ID from the `DOCUMENTS` table.
- **Property ID**: Unique integer ID from the `PROPERTIES` table.
- **Job ID**: Asynchronous Arq worker job UUID returned during upload.

### Step 2: Query Langfuse Console
1. Log into your Langfuse dashboard at `https://cloud.langfuse.com` (or your internal URL).
2. Go to **Traces** in the navigation sidebar.
3. In the search box, filter by `trace_id == <document_id>` or `trace_id == <property_id>`.

### Step 3: Inspect Node Breakdown
- Click on the target trace to open the execution timeline.
- **Verifying Classification Retries**: Look for `classify_severity` appearing multiple times. If average confidence fell below `0.70`, you will see `verify_classifications` emit a loopback routing event to `classify_severity` with verifier feedback.
- **Auditing Citations**: Open the `synthesize_report` node span to verify that every item in `citations` matches the verbatim `source_quote` (< 20 words) extracted in `classify_severity`.
- **Inspecting Anti-Fraud Flags**: Open the `compare_claims` node trace under the `property_id` trace to review the exact input listing text vs image room distribution and defect list.

---

## 4. Node Trace Reference Table

| Agent | Node Name | Type | Input Context | Tracked Metrics |
|---|---|---|---|---|
| Due-Diligence | `extract_defects` | Local LLM | Extracted PDF text | Defects list |
| Due-Diligence | `classify_severity` | Local LLM | Raw defects + PDF context | Severity (`low`/`med`/`high`), `source_quote`, confidence |
| Due-Diligence | `verify_classifications` | Local LLM | Severity quotes vs PDF | Average confidence score, retry trigger (< 0.70) |
| Due-Diligence | `cross_reference_photos` | Pure Python | SQLAlchemy `PROPERTY_IMAGES` | Quality scores, room tags, photo correlation flag |
| Due-Diligence | `estimate_costs` | Rules / LLM | Verified defect items | Estimated repair cost range e.g. `$300 - $800` |
| Due-Diligence | `synthesize_report` | Local LLM | All verified defects & photo data | Final `DueDiligenceReport` schema & `citations` |
| Verification | `compare_claims` | Local LLM | Title, description, photos, defects | `list[VerificationFlag]` |
| Verification | `persist_flags` | Pure Python | Generated flags | Saved DB records count |
| Verification | `admin_escalation` | Pure Python | Severity flags | Admin queue moderation status update |
