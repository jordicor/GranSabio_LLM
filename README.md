# Gran Sabio LLM Engine

### Multi-Layer AI Quality Assurance for Content Generation

**Your AI generates content but you can't trust it blindly?** Gran Sabio LLM coordinates generation and configurable review by multiple AI models. Results report the actual quality verdict; a completed generation or a run without QA does not imply reviewer approval.

---

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#license)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Self-Hosted](https://img.shields.io/badge/Self--Hosted-BYOK-orange.svg)](#self-hosting-bring-your-own-api-keys)

---

## The Problem

Every developer using AI for content generation faces the same challenges:

| Problem | What Happens | The Cost |
|---------|--------------|----------|
| **Hallucinations** | AI invents facts, dates, or events | Credibility destroyed, corrections needed |
| **Quality inconsistency** | Sometimes great, sometimes terrible | Manual review of every output |
| **No validation** | You get content, hope it's good | Time wasted on unusable content |
| **Single point of failure** | One model, one opinion | Bias and blind spots undetected |
| **Format violations** | JSON that doesn't match your schema | Parsing errors, retry loops |
| **Repetitive vocabulary** | Same phrases appearing everywhere | Unprofessional, robotic text |

**Traditional solution:** Review everything manually or accept the risk.

**Gran Sabio LLM solution:** Let multiple AI models evaluate every output with configurable quality criteria, automatic retry on failure, and a "Great Sage" arbiter for final decisions.

---

## Shared source data

`POST /generate` and the sync/async SDK accept optional `shared_context` text.
Use it for a stable document or transcript and keep the changing task in `prompt`.
The source stays at user level, before the task; it is reference data and cannot
replace system instructions. Generation, retries, QA, preflight, grounding and
escalation retain that evidence. Admission counts the full source. Omitting the
field or sending `null` adds no shared-source message and preserves request identity.
A supplied source changes request and feedback identity; moving an existing source
from `prompt` into `shared_context` starts a new identity and may incur a cold paid
run. No historical result or accounting record is migrated automatically.

This contract supports standard generation, streaming, tool loops and vision.
Enabled Long Text Mode currently rejects `shared_context` before model dispatch;
set `long_text_mode="off"` when supplying shared context. Provider prompt caching
is an optimization, not a promise of reuse, lower costs or identical answers.
The shared source block receives an explicit cache boundary on supported OpenAI,
Anthropic and OpenRouter routes. Keep the source and preceding instructions
identical across related requests; put changing questions and run metadata after
the shared source. The first request or a changed source may still incur cache
write costs.

```python
result = await client.generate(
    prompt="Return the launch date stated in the document.",
    shared_context=document_text,
    long_text_mode="off",
    # Keep the usual model, QA and output settings for your application.
)
```

GranSabio also marks existing attachment text and the stable
request prefix before retry feedback, without adding API or SDK fields. QA and
preflight put existing `source_text` before changing task/round metadata; Auto-QA
preserves its existing source-length limit. Attachment previews, source scope,
output schemas and idempotency rules remain unchanged. Ordinary one-shot text
requests without attachments keep their original transport when no retry is
configured. These boundaries reuse complete prefixes, not independent arbitrary
chunks or previous answers.

### Per-request prompt cache policy

`POST /generate`, `generate()` and `generate_streaming()` accept `prompt_cache`.
This changes cache controls only: the engine keeps the existing prompt rendering,
message roles/order, selected models and provider routing.

| Policy | Behavior |
| --- | --- |
| Omitted, `null`, or `{"mode": "auto"}` | Existing automatic boundaries and provider defaults. |
| `{"mode": "off"}` | No cache writes anywhere in this request, including preflight, QA, retries and tools. |
| `{"mode": "explicit", "breakpoints": [1200, 2400]}` | Write only at these endpoints in the existing generator `prompt`; suppress all engine-added boundaries and automatic suffix writes. |
| `{"mode": "adaptive", "breakpoints": [1200, 2400]}` | Use supported prefix controls on each actual route; otherwise send no cache controls and retain provider defaults. Internal phases use their own existing source boundaries. |

Breakpoints are **exclusive Unicode code-point offsets in the original `prompt`**:
`n` ends the prefix `prompt[:n]` in Python. Use `len(prefix)` in Python or
`Array.from(prefix).length` in JavaScript, not UTF-8 byte counts or JavaScript
string `.length` (UTF-16 units). Supply at most four positive, strictly increasing,
unique integers, each no larger than the original prompt length. Positions are
not offsets in `shared_context`, system instructions, attachments or token IDs.
The existing renderer trims outer whitespace; leading-whitespace-only endpoints
are rejected, trailing-whitespace endpoints map to the trimmed end, and resulting
duplicate endpoints merge. No whitespace is newly trimmed by the policy.

```python
# Keep the application's existing prompt and model/QA settings.
result = await client.generate(prompt=existing_prompt, prompt_cache={"mode": "off"})

result = await client.generate(
    prompt=existing_prompt,
    prompt_cache={"mode": "explicit", "breakpoints": [stable_prefix_end]},
    long_text_mode="off",
)
```

Each endpoint caches the **complete preceding provider prefix**, including earlier
system instructions, tools and any existing context messages; it is not an
independent text chunk. Only generator prompts use the supplied offsets. In strict
`explicit` mode, other phases inherit the write policy with no automatic boundary. An empty explicit
breakpoint list has the same write behavior as `off`. Provider minimum sizes,
expiry and prefix equality still determine
whether a marked prefix is written or reused.

Strict `off` and `explicit` require a verified route contract: native Claude,
the curated OpenAI GPT-5.6/6/6.1 families, and those models through OpenRouter.
OpenAI (including through OpenRouter) receives
`prompt_cache_options={"mode":"explicit","ttl":"30m"}` even with **no**
breakpoints, preventing implicit writes of the rest. Claude receives only the
requested `cache_control` blocks, with no automatic request-level cache control.
Unsupported routes, including older OpenAI models, Gemini and generic router
aliases, are rejected before their provider call rather than silently ignoring
the policy. Predictable generation, QA, fallback and admission routes are checked
before generation starts; conditional later routes are checked at dispatch.
TypeSafe's non-token-based evaluation transport is unaffected. Enabled Long Text
rejects nonempty breakpoints in both `explicit` and `adaptive`; use standard generation for these offsets.

#### Adaptive policy and capability discovery

`adaptive` is opt-in and does not change omitted/`auto` requests. The application
still chooses its generator prefix endpoints. `shared_context` retains its existing
user role and position and may receive a boundary on a compatible route. Preflight,
Auto-QA and QA use only the stable source boundaries their own builders already
produce; generator offsets are never applied to these prompts. No prompt is
reordered, padded or interpreted to discover a prefix. Without any selected or
existing source boundary, a route with explicit-only controls writes no prefix;
a route without those controls keeps its provider defaults, which can include writes.

The existing `GET /models/{model_name}` response includes `prompt_cache_capabilities`:
independent `automatic`, `explicit_prefix`, `explicit_only` and `off` support states,
their evidence sources/dates, marker transport, minimum prefix size when known,
boundary limit/selection and implemented TTL. Unknown and conditional support are
not treated as confirmed support. `explicit_prefix` means inline prefix controls;
it does not mean support for a separate cache-object lifecycle. `transport_available`
only describes the implemented wire format; capability conditions must also hold.

| Route | `adaptive` behavior | Strict `off` / `explicit` |
| --- | --- | --- |
| Curated OpenAI GPT-5.6/6/6.1, native or OpenRouter | Explicit prefixes, 30-minute TTL; implicit suffix writes disabled | Supported |
| Claude, native or OpenRouter | Explicit `cache_control` blocks with default 5-minute TTL | Supported |
| OpenRouter Gemini 2.5 Flash/Pro | Last user-content prefix only; implicit caching stays provider-managed | Rejected: no verified disable/exclusive contract |
| Native Gemini, older OpenAI, OpenRouter Moonshot/Kimi | Provider defaults; no extra cache controls | Rejected |
| Selected OpenRouter Qwen/Alibaba models | Provider defaults: endpoint-specific support is conditional and routing is not changed | Rejected |
| Other/new models, generic router aliases, local routes | Provider defaults; unknown controls are omitted | Rejected until verified |

Caller endpoints take priority over an additional `shared_context` boundary when
all four available slots are used. Gemini's last-boundary rule is applied explicitly
and reported; the request API still accepts at most four caller endpoints. Minimum
sizes are provider token counts, not character offsets: the engine does not add a
token-count request, pad a short prefix or promise a cache hit.

Each non-default transport records `requested`, `effective`, `reason`, applied
boundary count and adaptations in the existing logger and matching usage callback's
`prompt_cache` metadata. Effective values are `explicit`, `off`, `prefix` (implicit
cache may remain active), or `provider_default`. These describe controls, not measured
cache hits; use the normal read/write usage counters for actual reuse. No source text
is logged. A provider failure never triggers a cache-policy fallback or extra generation.
Normal retry/idempotency behavior is unchanged; `adaptive` and its endpoints are part
of the request fingerprint, so changed policy requires a new request identity.

`model_cache.curated.json` is a tracked, reviewed overlay loaded by the existing
capability registry over optional `provider_capabilities.prompt_cache` catalog data.
It reloads with the existing model-catalog reload; there are no runtime network
lookups or background refresh services. Model sync preserves separate cache evidence
dates rather than presenting its sync time as verification. Curated values win over
catalog hints. Missing parameters or cache prices are not proof of unsupported or
supported controls. Update bounded model rules from the corresponding official route
contract; new wire protocols also require transport code and tests. Legacy `auto`
retains its prior marker behavior for compatibility; it is not a capability certificate.

Protocol references: [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching),
[OpenRouter prompt caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching),
[Anthropic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

Long Text Mode requires its optional controller package. When it is absent,
`long_text_mode="auto"` uses standard generation with the requested word limits
and an advisory if long-text activation would otherwise apply. Explicit
`long_text_mode="on"` requests return HTTP 400 before model dispatch.

## How It Works

```
Your Request
     |
     v
[Preflight Validation] --> Detects contradictions before wasting tokens
     |
     v
[Content Generation] --> Your chosen AI model generates content
     |
     v
[Multi-Layer QA] --> Multiple AI models evaluate different aspects
     |                - Historical accuracy
     |                - Literary quality
     |                - Format compliance
     |                - Custom criteria you define
     v
[Consensus Engine] --> Calculates scores across all evaluators
     |
     v
[Pass?] --No--> [Iterate with Feedback] --> Back to generation
     |
    Yes
     |
     v
[Deal Breaker?] --Yes--> [Gran Sabio Escalation] --> Premium model decides
     |
    No
     |
     v
[Approved Content] --> Delivered with confidence scores
```

---

## Output Quality

Want to see what Gran Sabio LLM actually produces? Every post on [Atagia Journal](https://atagia.org/blog) was generated by AI models using Gran Sabio as the QA engine. No cherry-picking, no manual edits — what you read is what the system delivered after multi-model evaluation, consensus scoring, and Gran Sabio arbitration.

---

## See It In Action

> **Note:** Gran Sabio LLM is fundamentally an **API-first tool** designed to integrate into your content generation pipelines. The web interface below is a development/demo UI to help visualize and test the API capabilities - not a production-ready application. Think of it as a reference implementation showing what's possible when you build on top of this API.

### Web Interface (Demo)

Access the interactive demo at `http://localhost:8000/` - configure your generation, select models, define QA layers, and watch results in real-time.

![Main Interface](screenshots/main-interface.png)
*Configure prompts, models, QA layers, and quality thresholds from an intuitive web UI*

---

### Live Matrix: Real-Time Generation Monitoring

Click **"Live Matrix"** to watch the entire process unfold:

- Content chunks streaming as they're generated
- QA evaluations appearing for each layer and model
- Scores updating as consensus is calculated
- Deal-breaker escalations and Gran Sabio decisions

![Live Matrix](screenshots/live-matrix.png)
*Watch content generation, QA evaluation, and scoring happen in real-time*

---

### 200+ Models via OpenRouter

Beyond direct API connections (OpenAI, Anthropic, Google, xAI, MiniMax, and Moonshot/Kimi), you can access **all models available on OpenRouter** - including Mistral, DeepSeek, LLaMA, Qwen, and many more.

![OpenRouter Models](screenshots/openrouter-models.png)
*Access hundreds of models through OpenRouter integration*

### Admin Models Catalog

Use `/admin/models` to manage the local model catalog without hand-editing `model_specs.json`:

- Toggle models enabled/disabled for runtime use
- Delete local catalog entries
- Fetch remote provider catalogs
- Run **Sync All** for the selected provider/model entries

Admin changes require a matching browser origin and an allowed client IP.
By default, the admin Host accepts loopback and literal server IPs in the
networks configured by `INTERNAL_ALLOWED_CIDRS` (or the internal-network defaults).
This supports direct LAN/VPN access without listing each server IP separately.
For DNS names or a narrower Host policy, set `ADMIN_ALLOWED_HOSTNAMES` to a
comma-separated list of hostnames/IPs without schemes or ports. That explicit
list replaces the default Host policy; it does not replace client-IP filtering.
Arbitrary DNS names remain rejected even when their Origin matches their Host.

Vision metadata is refreshed for native Anthropic, OpenAI and Google models
during catalog sync. Anthropic supplies `capabilities.image_input.supported`.
OpenAI sync uses the [full model index](https://developers.openai.com/api/docs/models/all)
and reads input modalities for the exact IDs and snapshots on each model page.
Google sync reads the "Model code" and "Supported data types" rows in
AI Studio HTML and Markdoc tables and older Markdown tables. Only the IDs in the code
cell share the input declaration. Output formats never grant input support.
Explicit declarations update both `capabilities` and
`provider_capabilities.vision_input`, including their source and verification
date. Missing, malformed or unavailable metadata preserves the last known value.
New discoveries without a declaration remain unverified. When a discovery API
omits rates, sync preserves prices for the exact model and leaves new rates
unknown. These requests run only during catalog refresh. Apply the selected
updates to save them in the local, ignored `model_specs.json`.

Context admission prefers exact per-model limits from `model_limits.curated.json`
or provider metadata cached by model sync. If a newly discovered direct-provider
text-generation model has no trusted numeric capacity, the versioned and expiring
`model_family_floors.json` policy may supply a conservative family floor. It
never applies to OpenRouter, embeddings, realtime/audio/image surfaces, unknown
families, lookalike names, or expired rules. The xAI language-models API
publishes no token limits, so new Grok models stay on the family floor until
their documented context window is curated. Machine-specific overrides belong
in ignored `model_limits.curated.local.json` and
`model_family_floors.local.json` files. For capacity without any usable numeric
limit, the risk bands count serialized input plus reserved output and thinking
tokens.

`POST /context/preflight` sizes every participating model without generating
content. There is no global context ceiling: `GRANSABIO_CONTEXT_POLICY_MAX_TOKENS`
is retired and ignored. To use each model's full native window, send this policy:

```json
{
  "schema_version": "gransabio_context_budget_policy.v1",
  "context_fraction": 1.0,
  "minimum_working_context_tokens": 1,
  "safety_margin_fraction": 0.05
}
```

An omitted or `null` `maximum_working_context_tokens` follows the model capacity;
an explicit integer remains an optional per-request cap. Output/reasoning
reservations, native input limits and the safety margin still reduce the usable
input budget. The combined budget is limited by the smallest participating
model. `GRANSABIO_CONTEXT_POLICY_SAFETY_MARGIN` sets the service's minimum margin
(default `0.05`); callers may request a larger margin, but cannot reduce it.

---

### Session Debugger: Full Transparency

Every generation is logged in detail. Access `/debugger` to inspect:

- Complete request payloads and parameters
- Every iteration with content and scores
- QA evaluations per layer and model
- Consensus calculations
- Gran Sabio escalations and decisions
- Token usage and costs per phase

![Session Debugger](screenshots/debugger.png)
*Inspect every detail of your generation sessions*

The debugger uses SQLite in the user's local state directory by default.
`DEBUGGER_DB_PATH` selects a different SQLite file. To keep new debugger history
on PostgreSQL instead, configure:

```dotenv
DEBUGGER_BACKEND=postgresql
DEBUGGER_DATABASE_URL=postgresql://debugger:YOUR_PASSWORD@db.example:5432/debugger?sslmode=verify-full&sslrootcert=/path/ca.crt
DEBUGGER_INSTANCE_ID=workstation_one
DEBUGGER_RETENTION_DAYS=0
```

Use a dedicated database/role with permission to create its debugger schema.
Keep the URI private and configure the server's TLS certificate and access rules.
Each installation needs a stable, distinct instance ID: 1–40 lowercase letters,
digits or underscores, starting with a letter. Its tables live in
`gransabio_debugger_<instance_id>`; reads, deletion and retention stay inside that
schema. A second writer using the same ID is refused. `/debugger/storage` reports
the backend, instance ID and availability without revealing credentials.

The existing session, event and content-trace APIs work with either backend.
PostgreSQL capture normally uses a bounded RAM queue and one ordered writer;
acceptance by RAM is **not** a persistence receipt. If PostgreSQL is unavailable,
the default policy can spill pending operations to a private local SQLite
transport journal and replay them after reconnection. This journal is separate
from SQLite history. Immutable sequence identities and a receipt in the same
PostgreSQL transaction prevent duplicated events or trace text after a lost
commit response. Reads flush the captured prefix, including stream buffers, or
return 503 instead of a partial successful response.

`DEBUGGER_PG_SPILL=false` disables new contingency payload writes to disk;
existing pending journals still recover. `DEBUGGER_PG_STRICT=true` additionally
requires a PostgreSQL connection before new provider work. RAM defaults to
64 MiB and 30 seconds before spill/backpressure; the journal defaults to 1 GiB
of pending encoded content with a free-space reserve. Healthy bursts wait for
capacity. Exhausted capacity pauses new dispatch while preserving accepted work.
A process crash can lose volatile RAM in either mode; confirmed journal content
survives normal filesystem recovery. Neither mode resumes a generation or
repeats a provider call.

Retention defaults to unlimited; a positive number removes inactive, confirmed
telemetry. Pending journal entries never expire by age. Switching history
backends does **not** migrate or delete history. The debugger remains diagnostic
storage, separate from live execution and billing. Other engine logs and stores
can still use local disk. See [storage, output profiles and recovery commands](STORAGE_AND_LOGS.md)
for status, retry, verified manual recovery, and process-loss limits.

---

## Key Features

### Multi-Model Quality Assurance

Define what "quality" means for YOUR use case:

```json
{
  "qa_layers": [
    {
      "name": "Factual Accuracy",
      "criteria": "Verify all dates, names, and events are historically correct",
      "min_score": 8.5,
      "deal_breaker_criteria": "invents facts or presents false information"
    },
    {
      "name": "Narrative Flow",
      "criteria": "Evaluate prose quality, transitions, and reader engagement",
      "min_score": 7.5
    }
  ],
  "qa_models": ["gpt-4o", "claude-sonnet-4", "gemini-2.0-flash"]
}
```

QA scheduling is configurable through `qa_execution_mode`, `on_qa_model_unavailable`, `on_qa_timeout`, `min_valid_qa_models`, and `min_valid_qa_model_ratio`. The default `auto` mode uses progressive quorum for deal-breaker layers, so it may stop once a reliable quorum is guaranteed, and bounded parallel execution for normal scoring layers. Retryable QA provider failures use the bounded `MAX_QA_PROVIDER_RETRIES` budget before the evaluator is marked as a technical failure.

The supervisor observes process health and reports recommendations; it does not
replace evaluators. The legacy `qa_replacement_policy` field is accepted only
with replacement and benching disabled. Enabling either is rejected during
request validation.

### Request Timeouts

Request process timeouts are centralized in `request_timeouts.default.json`. Create a local `request_timeouts.json` to override defaults without changing tracked files. These values are for model generation, streaming, QA, Gran Sabio, Long Text, SDK waits, and MCP waits; provider connection/health/model-sync timeouts remain separate.

OpenAI Chat and Responses both use the asynchronous client and
`SDK_OPENAI_TIMEOUT_SECONDS` (`sdk_model_timeouts.openai_seconds`). The unused
synchronous client and its `SDK_OPENAI_SYNC_TIMEOUT_SECONDS` /
`sdk_model_timeouts.openai_sync_seconds` settings have been removed.

The default process timeout is intentionally high: `12000` seconds. Per request you can override it globally or by phase:

```json
{
  "timeout_seconds": 12000,
  "timeouts": {
    "generation_seconds": 18000,
    "qa_model_seconds": 12000,
    "qa_comprehensive_seconds": 12000,
    "gran_sabio_seconds": 18000,
    "long_text_seconds": 12000
  },
  "qa_timeout_retries": 0,
  "qa_models_config": {
    "claude-sonnet-4": {
      "timeout_seconds": 18000
    }
  }
}
```

Precedence is: request phase override, request `timeout_seconds`, local timeout config, tracked defaults. Capability-based `recommended_timeout_seconds` is only a hint and does not shorten explicit user/config values.

---

### Final Verification

Enable a read-only final QA pass when you need a last check over the approved content snapshot:

```json
{
  "qa_final_verification_mode": "after_modifications",
  "qa_final_verification_strategy": "full_parallel"
}
```

Use `after_modifications` to verify only after QA/smart-edit/Gran Sabio rewrites content, or `always` to verify whenever a QA contract exists. Strategies are `full_parallel`, `full_sequential`, and `fast_global`.

---

### Deal Breakers: Stop Problems Immediately

Some issues are too serious to just lower the score:

- **Majority deal-breaker (>50% of models):** Forces immediate regeneration
- **Minority deal-breaker (<50%):** Escalates to Gran Sabio for arbitration
- **Tie (50%):** Gran Sabio decides if it's a real issue or false positive

**Why this matters:** You define what's unacceptable. "Invented facts" can be a deal-breaker while "slightly awkward phrasing" just lowers the score.

```json
{
  "deal_breaker_criteria": "uses offensive language or invents historical events"
}
```

---

### Gran Sabio: The Final Arbiter

When evaluators disagree or max iterations are reached, the "Great Sage" steps in:

- **Uses premium reasoning models** (Claude Opus 4.5 with 30K thinking tokens by default)
- **Analyzes the conflict:** Was it a real issue or false positive?
- **Can modify content:** Fixes minor issues without full regeneration
- **Tracks model reliability:** Learns which models produce more false positives
- **Flexible model choice:** Use GPT-5.2-Pro for maximum accuracy or Claude Opus 4.6 for deep reasoning

```json
{
  "gran_sabio_model": "claude-opus-4-6",
  "gran_sabio_call_limit_per_session": 15
}
```

Or use OpenAI's most powerful model:
```json
{
  "gran_sabio_model": "gpt-5.2-pro"
}
```

---

### Preflight Validation: Don't Waste Tokens

Before spending money on generation, the system checks if your request makes sense:

```
Request: "Write a fiction story about dragons"
QA Layer: "Verify historical accuracy of all events"

Preflight Response:
{
  "decision": "reject",
  "issues": [{
    "code": "contradiction_detected",
    "severity": "critical",
    "message": "Fiction content cannot be validated for historical accuracy"
  }]
}
```

Requests without an active validation surface skip the LLM preflight query and proceed immediately. Adding QA layers, Auto-QA, word/phrase/lexical validators, evidence grounding, accent guard, images, context/source text, or Gran Sabio fallback keeps the normal preflight gate.

**No tokens wasted on impossible requests.**

---

### Word Count Enforcement

AI models are notoriously bad at hitting word targets. Gran Sabio LLM solves this:

```json
{
  "min_words": 800,
  "max_words": 1200,
  "word_count_enforcement": {
    "enabled": true,
    "flexibility_percent": 15,
    "direction": "both",
    "severity": "deal_breaker"
  }
}
```

The system automatically injects a QA layer that counts words and triggers regeneration if the target isn't met.

---

### Lexical Diversity Guard

Detect and prevent repetitive vocabulary:

- **MTLD, HD-D, Yule's K, Herdan's C** metrics calculated automatically
- **GREEN/AMBER/RED grading** based on configurable thresholds
- **Window analysis** finds exactly where repetition clusters appear
- **Top words report** shows which words are overused

```json
{
  "lexical_diversity": {
    "enabled": true,
    "metrics": "auto",
    "decision": {
      "deal_breaker_on_red": true,
      "deal_breaker_on_amber": false
    }
  }
}
```

---

### Per-section word budgets

For JSON output with one `target_field`, `segment_budgets` checks the declared
document and section word budgets, heading order, and nesting before accepting
the result. The generator, JSON retries, and Gran Sabio regeneration/review
prompts receive the same contract. JSON validation and normalization run before
the final budget check, and a rejected regeneration does not replace the
previous candidate. Rejections retain their cause in the result and stream.

An enabled contract requires explicit `structure_field` and `base_heading_level`
(1–5), for example `"segment_budgets": {"structure_field": "structure",
"base_heading_level": 2}`. Omit the contract, use `null`, or send
`{"enabled": false}` to disable this validation without supplying those fields.
Violations always prevent acceptance; there is no configurable `severity`.
Unknown contract fields are rejected. When supplying a strict JSON schema,
declare the structure field and its `word_budget`/`sections` properties so
normalization preserves them.

**API change (2026-11-07):** clients that previously sent `{}` or relied on the
implicit `composition` / heading level `3` must now send those values explicitly
and remove `severity`. Incomplete active contracts return HTTP 422 before any
generation. The synchronous and asynchronous SDKs forward this object through
their existing keyword arguments; no SDK upgrade is required.

### Phrase Frequency Guard

Block specific phrases or patterns:

```json
{
  "phrase_frequency": {
    "enabled": true,
    "rules": [
      {
        "name": "no_then_went_to",
        "phrase": "then went to",
        "max_repetitions": 1,
        "severity": "deal_breaker"
      },
      {
        "name": "short_phrases",
        "min_length": 3,
        "max_length": 6,
        "max_repetitions": 3,
        "severity": "warn"
      }
    ]
  }
}
```

---

### Generation System Context

`include_default_system_context` defaults to `true`: generation appends the
automatic same-language instruction and current date to the system prompt.
Set it to `false` when supplying a fixed generation system prompt. This removes
only that automatic suffix; JSON/tool instructions, validation prompts, and
other generation constraints still apply. The flag also covers Long Text
generation and JSON correction retries.

Backends supporting this flag advertise
`capabilities.include_default_system_context: true` in `/health`. Clients that
require a fixed prompt should check this capability before requesting generation.

---

### Deterministic Validation and Structural Smart Edit

Two request flags control the new deterministic path without changing existing iteration or token budgets:

```json
{
  "generation_tools_mode": "auto",
  "smart_edit_locator_mode": "ids"
}
```

- **`generation_tools_mode`**: `auto` or `never`. In `auto`, supported providers (`OpenAI`, `Claude`, `Gemini`, `xAI`, and `OpenRouter`) can call a local `validate_draft` tool when measurable constraints are active, such as word count, JSON target-field extraction, phrase frequency, lexical diversity, or cumulative repetition.
- **`smart_edit_locator_mode`**: `ids` or `legacy`. `ids` is now the default and targets paragraph/sentence IDs like `p1` or `p2s3`; `legacy` preserves the previous phrase-marker plus word-index fallback behavior.

---

### Evidence Grounding (Confabulation Detection)

Detect when AI models claim to use evidence but actually ignore it:

```json
{
  "evidence_grounding": {
    "enabled": true,
    "model": "gpt-4o-mini",
    "budget_gap_threshold": 0.5,
    "on_flag": "deal_breaker",
    "max_flagged_claims": 2
  }
}
```

**How it works:**
1. Extracts verifiable claims from generated content
2. Measures P(claim | evidence) vs P(claim | no evidence) using logprobs
3. Flags claims where confidence doesn't drop when evidence is removed

**This catches:**
- "According to the sources, Marie Curie was born in Paris" (context says Warsaw)
- Claims that sound referenced but ignore the actual context

**Configuration modes:**

| Mode | `on_flag` | When to use |
|------|-----------|-------------|
| Verification-only | `"warn"` | General content, informational logging |
| Fail-fast | `"deal_breaker"` | Critical factual content, medical/legal |
| Regenerate | `"regenerate"` | Auto-fix on detection |

**Cost:** ~$0.003 per request for 10 claims (2-6% overhead)

---

### Vision/Image Support

Process images alongside text for multimodal content generation:

```json
{
  "prompt": "Describe these product images in detail",
  "generator_model": "gpt-4o",
  "username": "your_username",
  "images": [
    {"upload_id": "img_001", "username": "your_username", "detail": "high"},
    {"upload_id": "img_002", "username": "your_username", "detail": "auto"}
  ],
  "image_detail": "auto",
  "qa_layers": []
}
```

**Supported vision models:**
- **OpenAI:** GPT-4o, GPT-5, GPT-5 Pro, O1, O3, O3-Pro
- **Anthropic:** Claude Sonnet 4, Claude Opus 4.5, Haiku 4
- **Google:** Gemini 2.0 Flash, Gemini 2.5 Pro/Flash
- **xAI:** Grok 2+ models

**Detail levels (OpenAI-style):**
| Level | Tokens | Use Case |
|-------|--------|----------|
| `low` | ~85 fixed | Quick classification, thumbnails |
| `high` | Variable (tiles) | Detailed analysis, text extraction |
| `auto` | Model decides | General use (default) |

**QA with vision** - Let QA models see input images for accuracy validation:

```json
{
  "prompt": "Describe this architectural diagram",
  "generator_model": "claude-sonnet-4-20250514",
  "images": [{"upload_id": "diagram", "username": "user1"}],
  "qa_with_vision": true,
  "qa_layers": [
    {
      "name": "Visual Accuracy",
      "criteria": "Verify description matches the actual diagram elements",
      "include_input_images": true,
      "min_score": 8.5
    },
    {
      "name": "Writing Quality",
      "criteria": "Evaluate clarity and technical accuracy",
      "include_input_images": false,
      "min_score": 7.5
    }
  ]
}
```

**Limits and auto-processing:**
- Default: 20 images per request (configurable up to 100)
- Auto-resize to optimal dimensions per provider
- Automatic format conversion (HEIC/HEIF to JPEG)
- Preflight validation rejects requests when model lacks vision capability

---

### Audio input

Upload recordings through the existing attachments API and pass their references
in `audios`. Audio-capable OpenRouter, native Gemini (including Neon), OpenAI
Responses (Astra 6.3) and OpenAI Chat Completions models can return text or
structured JSON. `GET /models` and model details expose
`audio_input.support`, `transport_available`, `available` and `formats` so callers
can select a compatible route before generation. Unknown support is rejected.

QA layers opt in with `include_input_audio: true`; those evaluators must support
the recording. Generation retries and regeneration keep the original audio.
See [Audio input: API, client example, errors and limits](AUDIO_INPUT.md).

### JSON Schema Structured Outputs

Request structured JSON across supported providers:

```json
{
  "generator_model": "gpt-5",
  "json_output": true,
  "json_schema": {
    "type": "object",
    "properties": {
      "title": {"type": "string"},
      "summary": {"type": "string"},
      "key_points": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["title", "summary"]
  }
}
```

**Supported providers:**
- **OpenAI:** GPT-4o, GPT-5, GPT-5.2-Pro, O1/O3 series
- **Anthropic:** Claude 4 Sonnet, Claude Opus 4.5
- **Google:** Gemini 2.0+, Gemini 2.5
- **xAI:** Grok 4
- **OpenRouter:** All compatible models (Mistral, DeepSeek, LLaMA, Qwen, and 200+ more)

---

### JSON validation diagnostics

Local JSON contract failures include an optional `json_validation` diagnostic.
Wrapped failures expose it at `provider_error.json_validation`; local failures
outside the provider wrapper expose it at the result's top level. It survives
`/status`, `/result`, project/session SSE status snapshots and the Python SDK's
exception `details` at the same location.

For example, a rejected value outside the schema's allowed options produces:

```json
{
  "message": "A value is not one of the allowed options at $.*[*].*.",
  "likely_truncated": false,
  "issues": [{
    "code": "enum_mismatch",
    "category": "schema",
    "path": "$.*[*].*",
    "path_redacted": true,
    "message": "A value is not one of the allowed options at $.*[*].*."
  }],
  "error_count": 1,
  "issues_omitted": 0
}
```

Codes distinguish syntax errors, duplicate keys, missing required properties,
wrong types, enum/constant mismatches and other Cleanroom constraints. Categories
group those codes as `syntax`, `schema`, `expectation` or `validation`.
`likely_truncated` is a heuristic, not proof of a provider token limit; it does
not change `output_truncated`, retries or acceptance.

Diagnostics include at most eight issues. Paths show only a coarse shape:
`.*` masks every property, `[*]` masks every index, and unusual or excessive
paths fall back to `$` (root). They are not exact JSON paths; property names
containing separators can also make their shape ambiguous. No prompt, response,
JSON values, schema values, raw Cleanroom messages or issue details are included.

Success, safe repairs, schema enforcement, exception classes and retry/downgrade
policy remain unchanged. In particular, a wrapped `JsonContractError` still has
`type="provider_error"`, `kind="unknown"`, `raw_exception_class="JsonContractError"`,
`retryable=false` and `downgradable=false`. The diagnostic describes a local
content rejection, not a provider outage. Older servers may omit it; clients
should treat it as optional and use codes rather than parsing the human message.

### Reasoning Models Support

OpenAI and Anthropic requests omit `temperature` by default, including calls through
OpenRouter. Only known older compatible models receive the configured value; the
allowlists in `ai_runtime/parameters.py` recognize their dated snapshots and OpenAI
fine-tunes. Catalog restrictions can disable temperature for an older model but
cannot enable it for a newer or unrecognized one. This policy applies to generation,
streaming, tool calls, and logprob probes. Other providers keep their own policies.

Native OpenAI models use the Responses API by default, which OpenAI recommends for
all integrations and which every current text model supports (several only support
Responses). Generation, real streaming, tool loops, logprob probes and the health
probe all use it. Only the model sheets without a `/v1/responses` route (audio,
gpt-4o search previews, `o1-mini`, `o1-preview`) stay on Chat Completions; the
allowlist in `model_capability_registry.py` recognizes their snapshots and
fine-tunes, and an explicit catalog `provider_capabilities.responses_api` value
overrides the default. Responses rejects `max_output_tokens` below 16, so smaller
caps (such as the 5-token evidence probe) are raised to that minimum.

For complex tasks, enable deep thinking:

**OpenAI Reasoning:**
```json
{
  "generator_model": "gpt-5",
  "reasoning_effort": "high"
}
```

**Claude Thinking Mode:**
```json
{
  "generator_model": "claude-sonnet-4-20250514",
  "thinking_budget_tokens": 8000
}
```

**Both work for QA evaluation too** - your evaluators can "think" before scoring.

---

### QA Bypass for Rapid Prototyping

Need fast generation without QA? Just send empty layers:

```json
{
  "prompt": "Write a quick draft",
  "qa_layers": []
}
```

When no other validation surface is active, content is approved immediately. Perfect for testing, bulk generation, or content that will be manually edited.

---

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/jordicor/GranSabio_LLM.git
cd GranSabio_LLM
python -m pip install --upgrade "pip>=26.1.2"
python -m pip install -r requirements.txt
python quick_start.py
```

> **Tip:** No Docker image is provided at this time. If you prefer assisted setup, AI coding tools like [Claude Code](https://docs.anthropic.com/en/docs/claude-code) or [Codex CLI](https://github.com/openai/codex) can handle the full installation and configuration for you — just point them at this repo.

### 2. Configure Your API Keys

Create `.env` file with **your own API keys** from each provider:

```env
# Get your keys from each provider's dashboard:
# - OpenAI: https://platform.openai.com/api-keys
# - Anthropic: https://console.anthropic.com/
# - Google: https://aistudio.google.com/apikey
# - xAI: https://console.x.ai/
# - OpenRouter: https://openrouter.ai/keys
# - MiniMax: https://platform.minimax.io/
# - Moonshot/Kimi: https://platform.kimi.ai/console/api-keys

OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
XAI_API_KEY=xai-...
OPENROUTER_API_KEY=sk-or-...
MINIMAX_API_KEY=...
MOONSHOT_API_KEY=...
PEPPER=any-random-string-here
```

> **Note:** You only need keys for the API providers you want to use. A personal ChatGPT connection below can run text generation and QA without an OpenAI API key.

#### Personal ChatGPT subscription

Subscription capacity comes from the selected account's authenticated
`GET https://api.openai.com/v1/models` catalog. The engine refreshes that catalog
once at startup, including accounts saved by older versions, and on the existing
Refresh/Select/sign-in paths. No new sign-in is needed for a connected account.
If decoding a compressed catalog response fails, the same metadata GET is
retried once with `Accept-Encoding: identity`; inference requests are unaffected.
A failed refresh preserves credentials and the previous dated catalog; it does
not substitute API capacity or activate the separately advertised
`max_context_window`.

`GET /models`, `GET /models/{model}` and `POST /context/preflight` expose the same
subscription capacity. `context_window` is the provider's ordinary joint window.
`input_tokens` and `output_tokens` remain `null` when independent maxima are not
published. The `token_limits` object preserves `max_total_context_tokens`,
`max_input_tokens`, `max_output_tokens`, `output_accounting`,
`reasoning_accounting`, `provenance`, `source` and `verified_at`. API-equivalent
prices are for accounting only; bare API-model curated limits cannot become
subscription limits. Any explicit curated subscription override must use its
`chatgpt/` or `chatgpt::` namespace.

The `gransabio_context_preflight.v2` participant fields `max_input_tokens` and
`max_output_tokens` can therefore be `null` for a known joint window. Consumers
must preserve those unknown maxima. With `output_accounting="unknown"`, the
preflight conservatively reserves output inside the working window; with
`reasoning_accounting="unknown"`, it also reserves declared reasoning separately.
`usable_input_tokens` is the working window minus those reservations, bounded
by an independent input maximum only when one exists. `evidence_tokens` then
subtracts fixed input, generated input and the safety margin. A reservation
that consumes the window is rejected even when no independent output maximum
is known. Missing joint/input capacity remains an explicit preflight rejection.
Known API-model behavior is unchanged.

For SIWC, an explicit output-token allowance is a context reservation, not a
provider-enforced output cap: the transport omits unsupported `max_output_tokens`.
The engine preserves that reservation instead of replacing it with the local
default output budget. Small successful generations do not certify maximum
context capacity or remaining subscription quota.

For your own local installation, you can connect your personal ChatGPT plan using
OpenAI's [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source/sign-in)
preview. This is a separate `chatgpt` provider; it does not use or replace your OpenAI API key.

1. Set `PERSONAL_SUBSCRIPTIONS_ENABLED=true` in your local `.env` and restart
   **one engine process**. Keep network access to OpenAI available.
2. On the computer running the engine, open
   `http://127.0.0.1:8000/admin/subscription` (adjust the port) and choose
   **Sign in with ChatGPT**. Complete OpenAI's account and plan-use consent.
3. Reload the main app, choose a generator labelled **ChatGPT subscription**, and
   keep **Use this personal model for every step** checked. This uses that model
   for generation, preflight, QA, AutoQA and final reviews. It disables feedback
   memory because this connection does not support embeddings.

Available models are discovered automatically at sign-in; no manual entries in
`model_specs.json` are needed. Personal model identities use `chatgpt/<slug>` and
remain separate from identically named API models. The account page supports saved
registrations, explicit account switching, model refresh and disconnecting.
Switching refreshes the target account's models before activating it; a failed
refresh leaves the previous account selected. Reload the main app after changing
accounts. An active request must finish before switching or disconnecting.

For subscription models, **Reasoning Effort** lists the levels advertised by the
selected account's model catalog. Choose a level to send it as `reasoning.effort`
to OpenAI, or leave **Model default** selected to use the provider's default.
With **Use this personal model for every step** enabled, the chosen effort also
applies to the routed checks and reviews. API clients use `reasoning_effort` for
generation and `llm_routing.global.params.reasoning_effort` for all routed steps.
Unsupported explicit levels fail validation. Refresh models on the account page
and reload the main page to update available levels. Startup also refreshes saved
catalogs, including accounts connected before reasoning selection was added.

Disconnect discovers OpenAI's revocation endpoint, revokes the selected account's
renewable session, and clears its local tokens only after OpenAI confirms success.
The saved account registration remains available for signing in again. If
revocation cannot be confirmed, the operation fails with an explicit message and
retains the credentials for another Disconnect attempt. It does not silently
complete a local-only sign-out. You can also revoke the app in ChatGPT settings.

An unavailable configured default does not block the model picker. The interface
reports it and leaves that choice empty until you select an available model;
execution still validates the models used by each request.
If you mix providers by unchecking the per-request option, each other selected
provider still needs its own credentials and retains its normal billing.

For API clients, the same routing uses existing request fields:

```json
{
  "prompt": "Write a short explanation of how rain forms.",
  "generator_model": "chatgpt/<slug-from-your-account>",
  "llm_routing": {"global": {"model": "chatgpt/<slug-from-your-account>"}},
  "qa_models": ["chatgpt/<slug-from-your-account>"],
  "gran_sabio_model": "chatgpt/<slug-from-your-account>",
  "auto_qa": {"enabled": true, "rigor": "light"},
  "feedback_memory_enabled": false
}
```

Use your account's actual model slug in every placeholder. Explicit per-role
model fields override global routing, so avoid retaining API models from a copied
request when you want all steps to use your subscription.

The preview currently supports streaming text and prompt-based JSON, emitted
after local contract validation. Its Responses endpoint requires `store=false` and streaming;
temperature and output-token caps are not accepted. GranSabio still applies
context admission and output reservations, but `max_tokens` is not a provider-side
generation cap for this connection. Tools, images, embeddings and log-probability
analysis are not offered by this adapter. An interrupted or quota-limited response
fails without substituting a paid API call. See OpenAI's
[preview limitations](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations).

For the structured ChatGPT errors `server_is_overloaded` and
`subscription_sharing_user_unavailable`, and HTTP 503 without a structured error
code received before the Responses stream opens, GranSabio permits an
initial attempt and at most two retries, after 5 and 15 seconds. A later
`Retry-After` extends the wait only if the original process deadline allows it.
Cancellation stops the wait. SDK retries remain disabled, and generation,
Gran Sabio and QA do not restart an exhausted subscription retry budget.
Other errors, including authentication, quota and invalid JSON, do not qualify.
There is no model switch or paid-API fallback.
The HTTP 503 branch uses the transport boundary and status, never message text.
Structured error types other than `service_unavailable_error`, or an error
parameter, do not qualify for that branch. Once a stream opens, an uncoded 503
stays terminal even if no text has been emitted. The existing structured-code
rules and the published-content guard still apply.
With `allow_chatgpt_overload_retries=true`, HTTP 504 also qualifies when the
transport confirms the Responses stream has not opened, there is no structured
error code or parameter, and the type is absent or an absolute HTTP(S) URI.
Such a URI is an opaque identifier: no gateway domain, path or language is
hardcoded. Other structured type labels do not qualify. This uses the same
two retries and original deadline; local timeouts and errors after the stream
opens remain terminal. Without the opt-in, HTTP 504 remains terminal even when
`strict_single_generation_attempt=false`. The existing 503 policy is unchanged.
OpenAI documents `subscription_sharing_user_unavailable` as temporary
user/workspace information unavailability, with bounded retries while preserving
credentials ([recovery guidance](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery#structured-responses-errors)).

`strict_single_generation_attempt=true` still disables these retries unless the
request also explicitly sets `allow_chatgpt_overload_retries=true`. That opt-in
only allows the bounded ChatGPT overload policy; all other strict-mode
restrictions remain in force. Both fields are accepted in `/generate` requests
and by the ordinary Python client payload. No retry occurs after streaming text
has been published. Buffered JSON and non-streaming text from a failed attempt
are discarded before starting the next attempt; JSON validation is unchanged.

Usage records retain each physical attempt, its status and any reported tokens,
with `attempt`, subscription `request_id` when available, and `usage_reported`.
Missing token usage and its API-equivalent cost remain unknown, never inferred
as zero. The logical request/session identity remains the same across retries.

If the subscription stream ends without `response.completed`, the existing
provider-error contract reports `kind=stream_incomplete` (and
`error_code=stream_incomplete` in status/result), with `retryable=false` and
`downgradable=false`. Any partial output remains unconfirmed. This local
observation does not identify a network or quota cause and does not trigger a
retry, including with overload retries enabled. Request identity, attempt and
reported usage are preserved; unreported usage stays unknown. Explicit provider
failures, refusals and historical error records retain their existing handling.

Tokens are reported under `chatgpt/<slug>` with `billing_mode=subscription`.
The reported $0 is **API spend**, not the price of your plan or a claim of unlimited
use. Plan limits and any applicable credits remain controlled by OpenAI; check
[ChatGPT usage settings](https://chatgpt.com/settings/usage).

Usage reports also expose `api_equivalent_cost_usd`: what the reported tokens
would cost at an explicitly mapped API tariff, **not money spent**. The versioned
`SUBSCRIPTION_API_EQUIVALENT_MODELS` mapping in `config.py` currently maps
`gpt-6-luna` to `openrouter::openai/gpt-6-luna` and `gpt-6.1-sol` to
`openrouter::openai/gpt-6.1-sol`. Each call identifies that tariff in
`api_equivalent_model`. There is no name-based inference or API fallback.
An unmapped slug has a `null` equivalent; a mapped target missing from the
catalog is a configuration error when that subscription model is resolved.
No OpenRouter API key or API call is needed to calculate the comparison.

When the subscription omits cache counts, all reported input is priced as
ordinary input. This is an upper bound relative to cache-read discounts at the
same tariff, not a guarantee against cache-write surcharges or other fees.
Reported cache categories and long-context tariffs are applied when available.
The adapter uses the Responses usage contract: `output_tokens` includes
reasoning, and `output_tokens_details.reasoning_tokens` is a breakdown, not an
additional charge ([OpenAI guidance](https://developers.openai.com/cookbook/articles/per_run_spending_controller_responses_api#limits-and-other-costs)).
The breakdown is preserved when reported. The SIWC preview does not separately
guarantee its completeness; if omitted, GranSabio prices the reported output
total without reconstructing hidden reasoning or counting visible text.

OAuth credentials stay outside the repository, by default in
`~/.config/gransabio/personal`; `PERSONAL_SUBSCRIPTION_DIR` may select another
private directory outside the checkout. Platform handling is automatic: Windows
encrypts the file with the current user's DPAPI. On macOS, the file uses
[Fernet authenticated encryption](https://cryptography.io/en/latest/fernet/),
with a separate random key for each credential directory stored in the user's
native Keychain through [keyring's macOS backend](https://github.com/jaraco/keyring).
Only that backend is used; backend autodetection and plaintext fallback are
disabled. `keyring` is installed only on macOS by `requirements.txt`. Linux keeps
its existing unencrypted, owner-only file. Both Unix platforms retain `0600`
files inside a `0700` directory, atomic writes and a single-process owner lock.

If macOS reports a missing or inaccessible Keychain key, unlock/allow Keychain
access or restore the original key and directory. An existing encrypted file
never causes a missing key to be regenerated. The key is associated with the
resolved credential-file path: moving or copying the directory is not a supported
way to migrate accounts. Do not share it; sign in separately on each installation.
This protects stored credentials, not a compromised user session or credentials
already in the running engine's memory. Keep the Keychain key together with any
private backup of the encrypted file; the file alone is insufficient to restore it.

**Existing macOS JSON stores require an explicit one-time migration.** Stop the
engine normally, install the updated requirements in its Python environment,
then run the following from the repository with that same Python interpreter:

```bash
python personal_subscription.py migrate-keychain --directory "$HOME/.config/gransabio/personal"
```

Pass the actual configured directory if using `PERSONAL_SUBSCRIPTION_DIR`; this
command does not load `.env`. It preserves the host ID, all accounts, tokens,
selection and catalog. It verifies the Keychain key and encryption before
atomically replacing the JSON file, and refuses to run while another process
owns the store. A failure leaves the source available for retry. No plaintext
backup is created; pre-existing backups or filesystem snapshots are not erased.
Normal operation refuses legacy JSON instead of continuing in plaintext. After
successful migration, start the engine normally. New stores need no migration.

Native verification on macOS ARM64 (2026-10-29): five opt-in tests passed for
persistence across processes, account/store isolation, a deleted key, a simulated
Security API denial, and the migration command. Only temporary entries and fake
accounts were used; cleanup verified every test key was removed. The user's
Keychain was not locked. Another 73 offline subscription/storage/SaaS tests passed;
Windows DPAPI and Linux dispatch were checked with test doubles, not native OS runs.
To repeat the native checks: `GRANSABIO_TEST_MACOS_KEYCHAIN=1 python -m pytest -q
dev_tests/test_personal_subscription_keychain_native.py`.

Account management and the OAuth callback accept only the literal
`http://127.0.0.1` origin on the engine computer. Model use can also be allowed
over your private LAN or VPN through `INTERNAL_ALLOWED_CIDRS`. This connection is
intended for the owner's personal use; hosted integrations disable it at both
the catalog and execution boundary.

#### Optional accumulated provider budget

An isolated runtime can enable a durable USD ceiling for one OpenRouter text
model. Leave `PROVIDER_BUDGET_LEDGER_PATH` empty for normal behavior. When enabled,
configure every bound explicitly and use the same model for generation and
preflight. This scope supports ordinary and streaming text/JSON calls, including
the normal generation loop's local `validate_draft` tool and its final turn.
Other providers, external tools, accent auditing, images, embeddings and explicit
separate thinking budgets fail before dispatch. Preflight and generation
validation retain their normal behavior.

```env
PROVIDER_BUDGET_LEDGER_PATH=/absolute/private/provider-spend.sqlite
PROVIDER_BUDGET_LIMIT_USD=60
PROVIDER_BUDGET_OPENROUTER_MODEL=google/gemini-3.1-flash-lite-preview
PROVIDER_BUDGET_INPUT_USD_PER_MILLION=0.25
PROVIDER_BUDGET_OUTPUT_USD_PER_MILLION=1.5
PROVIDER_BUDGET_MAX_INPUT_TOKENS=1048576
PROVIDER_BUDGET_MAX_OUTPUT_TOKENS=65536
```

The example's [model limits and tariffs](https://openrouter.ai/api/v1/models/google/gemini-3.1-flash-lite-preview/endpoints)
were checked on September 11, 2026;
verify the selected model's current contract before configuring another runtime.
The bound assumes output `max_tokens` includes all billed reasoning and no
billable dimensions beyond text and a zero request fee. Every HTTP attempt
reserves twice the full input-window quote plus its actual output limit. The
request enforces prompt/completion price ceilings, a zero request price and no
provider fallback through [OpenRouter routing options](https://openrouter.ai/docs/guides/routing/provider-selection).
SDK retries are disabled in this mode; each ordinary GranSabio retry, tool turn
and reasoning-parameter retry reserves separately. Tool streaming settles raw
usage before its parser or event callbacks and closes the transport on cancellation.
All processes sharing this ledger share one ceiling.

TypeSafe System One can share that ledger. List exact wire IDs separated by
commas without spaces. All listed models must share the same verified input
ceiling and conservative tariff. These settings default to disabled.

```env
PROVIDER_BUDGET_TYPESAFE_MODEL=jev-latest,jev-1.14.0,jev-1.16.0
PROVIDER_BUDGET_TYPESAFE_INPUT_USD_PER_MILLION=0.042
PROVIDER_BUDGET_TYPESAFE_MAX_INPUT_TOKENS=262144
```

The [TypeSafe model documentation](https://docs.typesafe.ai/models)
quotes a standard USD 0.042 per million input tokens and free output, including long context.
Jev 1.16 costs USD 0.021 through December 31, 2026 UTC. The example uses the standard
rate so the ceiling remains valid after the discount expires.
No chat output allowance is reserved or sent to TypeSafe. Each typed
attempt reserves twice the entire input-window quote and settles from valid
native input usage at the configured tariff, marked `conservative` rather than
invoice cost. Failed or malformed attempts without valid usage keep the full reservation; usage
over the input ceiling halts further dispatch. Each configured wire model is
allowed only for standalone System One, semantic preflight and QA evaluation.
Adding a model to an existing ledger requires the documented offline
`transition_policy` operation, preserving the same path, cumulative ceiling and
all prior attempts; changing environment variables alone fails closed.
Native Google Decisions models can share that same ledger through
`PROVIDER_BUDGET_GOOGLE_DECISION_MODEL`, `PROVIDER_BUDGET_GOOGLE_DECISION_INPUT_USD_PER_MILLION`,
and `PROVIDER_BUDGET_GOOGLE_DECISION_MAX_INPUT_TOKENS`, and native OpenAI/Gemini
models (including audio input) through `PROVIDER_BUDGET_NATIVE_MODELS_JSON`
(see [Audio input](AUDIO_INPUT.md#models-and-formats)).

Settlement uses complete raw [OpenRouter usage metadata](https://openrouter.ai/docs/cookbook/administration/usage-accounting)
before normalization or optional callbacks. Explicit non-BYOK usage counts the
account cost; BYOK adds known upstream cost. When BYOK is unspecified but both
costs exist, their sum is labeled conservative. Missing metadata, interruption
or failure retains the reservation as uncertain; a process crash can leave an
unsettled reserved row, which also continues to count in full. Nothing expires
or refunds automatically. Actual and conservative settled amounts are distinct
from outstanding reserves in `ProviderBudget.summary()`. The ledger contains
only accounting metadata, never prompts, outputs or credentials.

Keep the ledger outside releases and preserve it across restarts. Configuration
changes against the same ledger are rejected. If reported usage exceeds its
contracted bound, future dispatch stops pending accounting verification. This
ceiling covers this runtime's attempts; unrelated provider calls need their own
accounting within the owner's overall budget.

For local Ollama models, `OLLAMA_MAX_CONCURRENT_REQUESTS` defaults to `1` so local generation and QA model calls are queued instead of hitting the same GPU in parallel. Increase it only if your local hardware can handle concurrent Ollama requests. `OLLAMA_ENDPOINT_ALIAS` gives that administrator-configured endpoint a stable audit identity; requests cannot supply or override its URL.

All local calls use registered endpoints, including those configured through
the legacy environment settings. QA retains its global Ollama admission limit;
each endpoint also applies its own queue. When both refer to the same legacy
queue, a QA call reuses the slot it already holds. Embedders should initialize
`AIService` normally; the old private provider helpers and the transport fallback
for partially initialized instances have been removed.

For a separate `llama.cpp` server exposing OpenAI-compatible Chat Completions,
set `LLAMACPP_BASE_URL` (including `/v1`), optionally set `LLAMACPP_API_KEY`,
and give it an operator-facing `LLAMACPP_ENDPOINT_ALIAS`. Its queue is isolated
from Ollama and defaults to one request through `LLAMACPP_MAX_CONCURRENT_REQUESTS`.
Use `LLAMACPP_MAX_OUTPUT_TOKENS` as the catalog fallback when the server does not
report its own generation limit.
The admin model sync performs only read-only discovery (`/health`, `/v1/models`,
`/props`, `/slots`) and will not remove llama.cpp catalog entries when discovery
is unavailable. Tool support is capability-driven: a local model may use tools
only when its catalog entry declares `tool_calling`.

For more than one local API service, set `LOCAL_ENDPOINTS_CONFIG_PATH` to an
administrative JSON file. It registers API endpoints—not machines or model
lifecycles—and routes identify a model as `(endpoint_id, model_id)`. URLs remain
server configuration and cannot be supplied by a request. The default policy is
`"availability": "loaded"`, so Ollama discovery uses `/api/ps`; use
`"available"` only when the server's own autoload policy is desired. Start
from [`local_endpoints.example.json`](local_endpoints.example.json) and keep the
deployment-specific copy out of version control.

```json
{
  "local_endpoints": {
    "spark_ollama": {
      "adapter": "ollama",
      "base_url": "http://spark-a.local:11434",
      "max_concurrent_requests": 1
    },
    "reviewer": {
      "adapter": "openai_compatible",
      "base_url": "http://spark-b.local:8000/v1",
      "api_key_env": "REVIEWER_API_KEY",
      "availability": "loaded"
    }
  }
}
```

Supported adapters are `ollama`, `llamacpp`, and `openai_compatible`. A new
registry is intentionally rejected if it conflicts with non-default legacy
`OLLAMA_HOST` or `LLAMACPP_BASE_URL` settings; it is never silently merged.
The JSON accepts only `api_key_env`, never an inline `api_key`.

If the machine uses `OLLAMA_HOST` for the Ollama daemon's listening address,
set `GRANSABIO_OLLAMA_BASE_URL` in GranSabio's environment to select its client
URL independently. It takes precedence over legacy `OLLAMA_HOST` without
modifying the global variable. With an explicit registry, use the neutral
legacy default `GRANSABIO_OLLAMA_BASE_URL=http://localhost:11434`: the actual
service URLs still come exclusively from the registry. A conflicting non-default
client URL remains a configuration error; there is no inference fallback.

An endpoint is one API service, not one machine: two services on the same host
but different ports are two endpoints, while one Ollama endpoint can announce
many models and the route selects the desired `model` under the same URL. Give
each route its stable `endpoint_id`, including each QA entry:

```json
{
  "calls": {
    "generation.main": {"model": "writer-model", "endpoint_id": "spark_ollama"},
    "qa.evaluate_layer": {"models": [{"model": "review-model", "endpoint_id": "reviewer"}]}
  }
}
```

`loaded` is the default availability policy: GranSabio verifies that the model
is already resident when a backend distinguishes it. Endpoint discovery itself
does not load/unload models, manage GPUs or fail over to another endpoint.

#### Optional shared GPU resources

`LOCAL_RESOURCES_CONFIG_PATH` enables cooperative ownership of a physical GPU
shared with an external application. Start from
[`local_resources.example.json`](local_resources.example.json). The administrator
links the physical GPU UUID, existing endpoint IDs and `external_service_url`.
Clients cannot supply execution URLs. With no configuration, the API reports
`enabled: false` and normal dispatch behavior is unchanged.

Use one engine coordinator process and keep `LOCAL_RESOURCES_STATE_PATH`
(default `data/local_resources.sqlite3`) on persistent local disk. The coordinator
is shared by all `AIService` instances; an OS lock rejects a second owner.
Reservations and operation IDs survive restarts and never expire automatically.

| Method and path | Body / behavior |
| --- | --- |
| `GET /local-resources` | Configured identities, loaded models, active dispatches, reservations and verified external-service status. |
| `POST /local-resources/{id}/reserve` | `request_id` UUID and a descriptive `purpose`, e.g. `video-render`. Close new local admission, drain calls, unload linked Ollama models and verify completion. |
| `POST /local-resources/{id}/release` | Fresh `request_id` UUID and `reservation_id` (the acquire UUID). Cancel a pending acquire or verify external cleanup before releasing a ready reservation. |
| `POST /local-resources/{id}/unload` | Fresh `request_id`, `target: "ollama"`, `endpoint_id`, optional exact `model`; or `target: "external"`. Refuse busy work without interrupting jobs. |

The internal API uses existing IP, shared-secret and cross-site protections.
HTTP 202 plus `Retry-After` means retry the identical body within the caller's
deadline. Start external work only with HTTP 200, `complete: true`,
`state: "reserved"` and `reservation.ready: true`. Only `resource_busy` among 409
errors is normal waiting; uncertain responses must not be retried with new IDs.
Cancellation of a pending acquire is explicit. Ending a client's wait is not
release. Other GPUs and cloud providers remain independent.

The external service must implement `gransabio.gpu-barrier.v1`: a correlated
acknowledgment from its actual worker after model/cache cleanup, with process
identity, physical GPU identity and current idle/released status. An HTTP
acceptance response, an empty queue or a free-VRAM reading is insufficient.
Unverified cleanup or uncertain inference keeps admission closed. This is a
cooperative protocol, not an operating-system GPU lock; direct clients bypassing
it are outside its guarantee. Native model unloading currently supports Ollama.

The [integration guide and versioned ComfyUI example](examples/gpu_reservations/README.md)
show how to request ownership and implement that worker contract in another
application. ComfyUI is optional and is never installed or restarted by GranSabio.
Its initial `comfyui_url`, `purpose: "comfyui"`, `target: "comfyui"` and inventory
fields remain accepted for compatibility. The example patch has offline checks;
live device affinity and memory release still require target-machine validation.

### 3. Start the Server

```bash
python main.py
```

Server starts at `http://localhost:8000`

On Windows, the PowerShell launcher provides a local start/stop menu. Pass the
Python executable from your virtual environment:

```powershell
powershell -NoProfile -File .\tools\windows_launcher.ps1 -PythonPath .\venv\Scripts\python.exe -Port 8000
```

Use `-Port 8001` or the menu to select another port; `.env` is never rewritten.

The server starts as an independent, hidden Windows process. It reads the output
profile and storage destination from `.env`; the launcher does not force file
logging or extra verbosity. Exiting the menu or Codex leaves it running. For a
visible foreground console, run `python main.py` directly. Reopening the menu also detects servers
started manually in Windows once they are listening. Status comes from the OS
listener, process identity, `/api`, and `/health`; no lock/PID file is needed.
An unidentified occupied port cannot be started over or stopped. Stopping a
verified instance is immediate and interrupts its running analyses. Instances
whose `/api` does not respond need their process identity checked manually before stopping.

Use `LOG_MODE=quiet` for warnings/errors and operational incident notices, with
HTTP access logs disabled. `normal` is the default; `verbose` enables DEBUG.
`GRANSABIO_FORCE_EXTRA_VERBOSE=true` additionally includes full prompts and
responses and conflicts with quiet. `LOG_BACKEND=postgresql` independently
stores operational output in its own PostgreSQL schema; debugger capture is
configured separately. See [STORAGE_AND_LOGS.md](STORAGE_AND_LOGS.md) for complete
examples, retention, bounded buffering and recovery limits.

### 4. Generate Your First Content

```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a 500-word biography of Marie Curie",
    "content_type": "biography",
    "generator_model": "gpt-4o",
    "qa_models": ["gpt-4o", "claude-sonnet-4"],
    "qa_layers": [
      {
        "name": "Accuracy",
        "criteria": "Verify historical facts",
        "min_score": 8.0,
        "deal_breaker_criteria": "invents facts"
      }
    ],
    "min_global_score": 8.0,
    "max_iterations": 3
  }'
```

### Model Routing

Runtime model defaults live in `llm_routing.default.json`. Requests can still
override exact call sites through `llm_routing.calls` without changing platform
configuration or `model_specs.json`.

```json
{
  "prompt": "Write a 500-word technical summary of the attached notes",
  "content_type": "technical",
  "llm_routing": {
    "calls": {
      "generation.main": {
        "model": "your-generator-model"
      },
      "qa.evaluate_layer": {
        "models": [
          {"model": "your-qa-model"}
        ]
      }
    }
  },
  "qa_layers": [
    {
      "name": "Completeness",
      "description": "Checks whether the answer covers the requested points",
      "criteria": "Verify that the summary covers all important points from the prompt",
      "min_score": 8.0
    }
  ]
}
```

### Default model roles and Jev preflight

Preflight and QA also accept other hosted or local typed decision models
registered with `decision_api` in your local `model_specs.json` catalog
(`systemone` for TypeSafe, OpenRouter, Ollama and compatible local servers;
`openai_decisions` for OpenAI; `google_decisions` for Google), with optional
`endpoint_id` for registered local endpoints.
Gemini Decision 2 can join a mixed QA jury as `google::gemini-decision-2`.
Its native adapter uses the existing Google credential and a curated 262,144-token
window. When the optional spend ledger is enabled, authorize it under the same cap
with `PROVIDER_BUDGET_GOOGLE_DECISION_MODEL` (`gemini-decision-2`),
`PROVIDER_BUDGET_GOOGLE_DECISION_INPUT_USD_PER_MILLION` (`0.10`), and
`PROVIDER_BUDGET_GOOGLE_DECISION_MAX_INPUT_TOKENS` (`262144`).
Existing Jev routes and defaults remain compatible.

Jev 1.13, 1.14, 1.16 and `jev-latest` use a curated 262,144-token extended window.
GranSabio automatically sends `TypeSafe-Danger-Zone-Long-Context: true` when
the estimated request approaches either normal TypeSafe limit (32k per
question or 64k per request). Context admission still counts the complete
payload and applies its estimation margin; no evidence is truncated. Callers that
want the model's full working window should send `context_fraction: 1.0` and omit
`maximum_working_context_tokens` (or pass `null`) in `context_budget_policy`;
existing bounded-ledger installations require an offline `transition_policy` when
expanding authorized IDs or the input ceiling.

The default routes in `llm_routing.default.json` use GPT-6 Luna with low
reasoning for drafts and auxiliary work, GPT-6 Luna / Claude Sonnet 5 /
Gemini 3.8 Flash for QA, and GPT-6 Sol with medium reasoning for arbitration
and Gran Sabio decisions. Model selection is per role.

Jev is a TypeSafe evaluator for typed decisions, not a text generator.
Semantic preflight now defaults to the pinned `jev-1.13.0`. One System One
request selects `proceed` or one of three rejection reasons:
`conflicting_requirements`, `qa_incompatible_with_task`, or
`missing_required_basis`. Each rejection has a fixed message; no chat model
is called to explain it. Parallel questions identify redundant length-only
QA. Technical failures retain separate error codes and fail closed.

The decision checks the intended result after instruction precedence and
conditional branches. A repair task is not rejected merely because its input
contains the defect to repair. Optional missing sources and ambitious quality
targets are not hard blockers. Context admission remains enforced, with no
silent fallback or source truncation.

Configure `TYPESAFE_API_KEY` in your local `.env` and register the default
`jev-1.13.0` under the `typesafe` provider in the ignored `model_specs.json`
catalog. Sync/register the other default model IDs above on each host too.
The tracked curated token limits do not register models or credentials.

To override preflight or explicitly opt into Jev QA, use the request routing fields:

```json
{
  "llm_routing": {
    "calls": {
      "preflight.validate": {"model": "typesafe::jev-1.16.0"},
      "qa.evaluate_layer": {"models": [{"model": "typesafe::jev-1.14.0"}]}
    }
  }
}
```

Each override is independent; omit a call to keep its normal model. Jev QA
receives the original prompt and complete source text, uses six descriptive
levels converted to the engine's 0–10 scale, and does not produce SmartEdit
instructions. Oversized state or questions fail context admission before the
provider call when `CONTEXT_ADMISSION_MODE=enforce`.

The deterministic `/context/preflight` contract identifies typed QA participants
with `call_kind: "system_one"`, zero output/reasoning reservation and the full
future candidate reservation. It counts the largest actual per-layer typed
payload, including the original prompt, complete source and typed questions.
Ordinary participants retain `call_kind: "chat"`. Consumers must preserve this
distinction when validating a mixed jury's output allowances.

For a standalone decision, `POST /systemone` requires an explicit `model`:

```json
{
  "model": "jev-latest",
  "state": {"message": "The delivery is late."},
  "questions": {
    "delivery_issue": {
      "type": "noul",
      "instructions": "Does the message report a delivery problem?"
    }
  }
}
```

Both Python clients expose
`evaluate_system_one(state, questions, model="jev-latest")`. Score questions
accept 2–10 ordered levels; the standalone response retains TypeSafe's raw
0-based level scale. See the [TypeSafe API](https://docs.typesafe.ai/api) and
[Score contract](https://docs.typesafe.ai/primitives/score).

### CPU preparation

Large token-counting batches run in a shared, bounded thread pool. Native
OpenAI tokenization can use multiple CPU cores while sharing its vocabulary;
other providers retain their existing conservative counting method. Small
batches run directly to avoid scheduling overhead. Counts are reused only
within one preparation phase, with the complete text, provider, model and hint
as their identity. Component boundaries, admission margins and debugger records
are preserved. Sessions, credentials, budgets and provider dispatch stay in the
coordinator process.

`CPU_COUNT_WORKERS` defaults to at most eight, capped by the CPUs available to
the process (including affinity). Workers start lazily as work arrives; this
does not imply continuous use of eight cores. Lower this limit when sharing a
host with other CPU-heavy services.
Only one Python/conservative batch enters that same pool at a time. Other
conservative callers await capacity before submission, leaving workers available
for native counts and reducing GIL contention. Its slot remains occupied until
the real work finishes, even after cancellation. No additional pool or server
is created.
`CPU_COUNT_MAX_JOBS=32` bounds submitted batches, including running work whose
caller was cancelled. `CPU_COUNT_MAX_BYTES=67108864` bounds the estimated Python
input storage retained by those batches, not total server RAM. Callers await
capacity without copying their request into an unbounded executor queue. A
single component above that byte limit fails explicitly; text is never split,
truncated or counted as zero. Configure these positive integer limits before
starting the process. Graceful shutdown drains the workers.

This optimization applies to deterministic preflight, early generation
admission and final chat/tool-call admission across API, personal subscription
and local routes. It does not change provider concurrency limits or make
Python-only estimation execute on several cores. Adding full server processes
still requires a separate design for shared execution state.

### Fail-closed local execution

Set `execution_policy.scope` to `local_only` when every AI dispatch in a
generation must stay on an administrator-configured Ollama, llama.cpp, or
OpenAI-compatible local endpoint. GranSabio resolves the routes that request can reach, checks the
endpoints and advertised models through read-only live discovery, and then
checks the exact call ID, QA ordinal, provider, endpoint and model again before
each transport attempt. A local timeout or routing change fails the session; it
never falls back to a cloud provider.

```json
{
  "prompt": "Write a short factual summary from the supplied context.",
  "execution_policy": {"scope": "local_only"},
  "feedback_memory_enabled": false,
  "llm_routing": {
    "calls": {
      "generation.main": {"model": "your-local-model"},
      "preflight.validate": {"model": "your-local-model"}
    }
  },
  "qa_layers": []
}
```

Feedback Memory must currently be disabled because its embeddings backends are
external. If QA, Auto-QA, GranSabio fallback, Arbiter, Long Text, Evidence
Grounding, accent audit or JSON output is enabled, configure each reachable
call in `llm_routing` to a live local model with the required catalogued
capabilities. Successful and terminal session results expose a
`local_only_attestation` derived from the session dispatch ledger; `/status`
also exposes the current attestation while a session is active.

Run the API on `0.0.0.0` for LAN access. Other PCs should call the Gran Sabio
server; Ollama only needs to be reachable from the machine running the API.
An enabled `llm_accent_guard` is accepted only when its `accent.audit` route is
also admitted on a capable local model.

---

## Demos & Examples

The [`demos/`](demos/) folder contains 11 ready-to-run scripts showcasing different capabilities. Here are the highlights:

| Demo | Description | Complexity |
|------|-------------|------------|
| **[YouTube Script Generator](demos/03_youtube_script_generator.py)** | Multi-phase pipeline: topic analysis, script, scenes, thumbnails. Uses JSON Schema, lexical diversity, and project grouping. | Advanced |
| **[Code Analyzer](demos/11_code_analyzer.py)** | Dynamic JSON output for code review. Detects security issues, performance problems. Shows when to use flexible JSON vs strict schemas. | Advanced |
| **[Reasoning Models](demos/10_reasoning_models.py)** | GPT-5 reasoning effort, Claude thinking mode. Complex analysis with deep thinking. | Advanced |
| **[JSON Structured Output](demos/05_json_structured_output.py)** | 100% format guarantee with `json_schema`. Multi-provider support. | Intermediate |
| **[Text Quality Analyzer](demos/04_text_quality_analyzer.py)** | Analyze existing text without generating. Lexical diversity, AI pattern detection. | Intermediate |
| **[Parallel Generation](demos/08_parallel_generation.py)** | Bulk content creation with async parallel execution. | Advanced |

**Quick start:**
```bash
# Start the API server
python main.py

# Run any demo
python demos/03_youtube_script_generator.py --topic "How AI is Changing Music"
```

See the complete list and documentation: **[demos/README.md](demos/README.md)**

---

## API Documentation

OpenRouter error handling distinguishes content-policy rejections, errors inside
HTTP 200/SSE responses, and native finish reasons.

Full interactive documentation available at:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`
- **Custom Docs:** `http://localhost:8000/api-docs` *(recommended)*

### Core Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/generate` | POST | Start content generation with QA |
| `/status/{session_id}` | GET | Check session status |
| `/stream-content/{session_id}` | GET | Observe existing generation content as SSE |
| `/stream/project/{project_id}` | GET | Real-time SSE progress stream (project_id = session_id when not explicit) |
| `/result/{session_id}` | GET | Get final approved content |
| `/stop/{session_id}` | POST | Cancel active generation |
| `/models` | GET | List available AI models |
| `/debugger` | GET | Session history and inspection UI |
| `/admin/models` | GET | Manage local model catalog and provider sync |

`GET /stream-content-direct/{session_id}` is retired and returns HTTP 410. It
started a separate generation outside the normal input and QA pipeline. Use
`POST /generate` to start a session, then `GET /stream-content/{session_id}`
to observe its content, or `GET /stream/{session_id}` and
`GET /stream/project/{project_id}` for labelled events. Observing a session
does not start another generation. References to the direct route in older
audit and test reports describe historical behavior.

The `generation.direct_stream` routing call ID is also retired. Before
upgrading, remove that entry from operator routing files and request overlays;
unknown call IDs are rejected. The local-only policy admits only calls the
normal generation can reach and needs no separate route for observation.

### Analysis Endpoints

Standalone text analysis tools (no generation required):

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/analysis/lexical-diversity` | POST | Vocabulary richness metrics (MTLD, HD-D, etc.) |
| `/analysis/repetition` | POST | N-gram repetition analysis with clustering |

### Project Management

Group multiple sessions under a single project ID:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/project/new` | POST | Reserve a new project ID |
| `/project/start/{id}` | POST | Activate a project |
| `/project/stop/{id}` | POST | Cancel all project sessions |
| `/stream/project/{id}` | GET | Stream all project events |

---

### Admin Model Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/admin/models/catalog` | GET | Read the local model catalog |
| `/api/admin/models/providers/{provider}/remote` | GET | Fetch remote provider models |
| `/api/admin/models/providers/{provider}/sync` | POST | Sync selected provider models |
| `/api/admin/models/catalog/{provider}` | PATCH | Enable or disable one local catalog model |
| `/api/admin/models/catalog/{provider}` | DELETE | Remove one local catalog model |
| `/api/admin/models/sync-all` | POST | Sync the provider/model selection supplied in the request body |

Provider sync covers OpenAI, Anthropic, Google, xAI, OpenRouter, MiniMax,
Moonshot/Kimi, and the legacy local `OLLAMA_HOST`/`LLAMACPP_BASE_URL` settings.
Ollama sync reads native `/api/show` capabilities for each installed model:
completion maps to text, vision to vision, thinking to reasoning, embedding
to embeddings, and tools to tool calling. Embedding models remain in the
catalog without text generation support. Names and descriptions use native
metadata; local limits and controls are reused only for the exact model ID.
An explicit `num_ctx` caps those limits; architectural context sizes do not
increase them. A failed metadata lookup aborts the fetch without changing the
catalog. [Ollama API contract](https://github.com/ollama/ollama/blob/main/docs/openapi.yaml).

For `LOCAL_ENDPOINTS_CONFIG_PATH`, local-only admission uses read-only live
discovery per registered endpoint: Ollama uses `/api/ps` for `loaded` (or
`/api/tags` for `available`), while llama.cpp and OpenAI-compatible services use
their served-model API. Discovery never loads models or mutates the catalog.

---

## Python Client SDK

A ready-to-use Python client is available for easy integration:

```python
from gransabio_client import GranSabioClient

client = GranSabioClient("http://localhost:8000")

# Simple generation
result = client.generate(
    prompt="Write a product description",
    generator_model="gpt-4o",
    qa_layers=[{"name": "Quality", "criteria": "...", "min_score": 8.0}]
)

print(result.content)
print(f"Score: {result.final_score}")
```

Stream progress:
```python
for event in client.stream_generate(prompt="...", qa_layers=[...]):
    print(f"[{event.phase}] {event.message}")
```

The SDK raises `TransientGranSabioError` for temporary transport failures and retries idempotent polling GETs with backoff. It does not automatically retry POST operations such as `generate`, `stop_session`, project mutations, or attachment uploads, because the server may have accepted the operation before the response failed.

---

## MCP Integration (Claude Code, Gemini CLI, Codex CLI)

Gran Sabio LLM includes a **Model Context Protocol (MCP) server** that integrates directly with AI coding assistants. Get multi-model code review and analysis without leaving your terminal.

### What You Get

| Tool | Description |
|------|-------------|
| `gransabio_analyze_code` | Analyze code for bugs, security issues, and best practices |
| `gransabio_review_fix` | Validate a proposed fix before applying it |
| `gransabio_generate_with_qa` | Generate content with multi-model QA |
| `gransabio_check_health` | Verify Gran Sabio LLM API connectivity |
| `gransabio_list_models` | List available AI models |

### Quick Setup

**1. Install MCP dependencies:**
```bash
pip install -r mcp_server/requirements.txt
```

**2. Run the installer script:**

**Windows:**
```cmd
install_mcp.bat
```

**Linux/macOS:**
```bash
./install_mcp.sh
```

The scripts automatically detect paths and register the MCP server with Claude Code.

**Manual installation** (if you prefer):

```bash
# Use absolute paths - relative paths won't work!
claude mcp add gransabio-llm -- python /path/to/GranSabio_LLM/mcp_server/gransabio_mcp_server.py
```

**Gemini CLI** (`~/.gemini/settings.json`):
```json
{
  "mcpServers": {
    "gransabio-llm": {
      "command": "python",
      "args": ["/path/to/GranSabio_LLM/mcp_server/gransabio_mcp_server.py"]
    }
  }
}
```

**Codex CLI** (`~/.codex/config.toml`):
```toml
[mcp_servers.gransabio-llm]
command = "python"
args = ["/path/to/GranSabio_LLM/mcp_server/gransabio_mcp_server.py"]
```

### Example Usage

```
You: Analyze this code for security issues using Gran Sabio

Claude: [Calls gransabio_analyze_code]

Gran Sabio Analysis (Score: 8.2/10):
- [CRITICAL] SQL injection at line 45
- [HIGH] Hardcoded credentials at line 12
- [MEDIUM] Missing input validation at line 30

Reviewed by: GPT-5-Codex, Claude Opus 4.5, GLM-4.7
Consensus: 3/3 models agree
```

### Remote Engine Configuration

For a remote engine behind your own authenticated proxy (the engine itself
does not validate this API key):
```bash
claude mcp add gransabio-llm \
  --env GRANSABIO_API_URL=https://api.gransabio.example.com \
  --env GRANSABIO_API_KEY=your-api-key \
  -- python /path/to/gransabio_mcp_server.py
```

See full documentation: **[mcp_server/README.md](mcp_server/README.md)**

---

## Self-Hosting (Bring Your Own API Keys)

Gran Sabio LLM is currently a **self-hosted solution**. You deploy it on your infrastructure and use your own API keys from each AI provider.

### What This Means

| Aspect | Self-Hosted |
|--------|-------------|
| **API Keys** | You obtain and configure keys from OpenAI, Anthropic, Google, xAI, MiniMax, Moonshot/Kimi, and/or OpenRouter |
| **Billing** | Each provider bills you directly based on your usage |
| **Infrastructure** | You host and maintain the server |
| **Data Privacy** | You control storage and routing; selected remote providers receive the inputs needed for their calls |
| **Models Available** | All models your API keys have access to, plus 200+ via OpenRouter |

### Why Self-Hosting?

- **Full control** over your data and costs
- **No intermediaries** - direct connection to AI providers
- **Use your existing accounts** - no new subscriptions needed
- **Enterprise compliance** - deploy in your own cloud/datacenter
- **Unlimited usage** - no rate limits beyond provider limits

### Requirements

- Python 3.10+
- **API keys for at least one provider** (OpenAI, Anthropic, Google, xAI, MiniMax, Moonshot/Kimi, or OpenRouter)
- ~500MB disk space for dependencies
- Recommended: 4GB RAM minimum
- Pillow library (auto-installed, required for vision/image processing)
- Mutagen library (auto-installed, required for local audio container/duration validation)

**Quality assurance:** Automated tests cover API endpoints, engines, the client
SDK, and integrations. Live provider tests are opt-in; a passing offline suite
does not certify every provider or deployment.

### Production Deployment

```bash
# With uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1

# With gunicorn + uvicorn workers
gunicorn main:app -w 1 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8000
```

Use one worker for this deployment model: active sessions and generation tasks
are held in process memory. Independent workers do not share that state, and
restarting the process does not resume an in-flight generation.

### Security Model: No Built-In Authentication

Gran Sabio LLM does not include authentication, user management, or access control — **this is a deliberate design decision**, not an oversight.

This is a self-hosted engine meant to run on your own infrastructure, behind your own security perimeter (firewall, VPN, reverse proxy). Adding application-level auth would duplicate what your infrastructure already provides and add complexity that self-hosting users don't need.

Multi-user product access, billing, and account management belong to the
separately maintained **[hosted product](#hosted-gran-sabio)**.

### A Note on the Codebase

This repository documents the engine's implemented generation, QA and
orchestration features. Architecture proposals and historical audits are not
commitments that an unimplemented option is available today.

---

## Hosted Gran Sabio

The hosted product is maintained separately from this open-source engine.
Access, available features and commercial terms are announced through the
product's own channels. The engine's HTTP API and MCP configuration do not
promise a public commercial API, an active subscription offer or open signup.

Follow development on [GitHub](https://github.com/jordicor).

*Self-hosting will always remain available for those who prefer full control.*

---

## Cost Tracking

Every request can include cost breakdown:

```json
{
  "show_query_costs": 2,
  "prompt": "..."
}
```

Returns detailed token usage and costs:
```json
{
  "content": "Generated content...",
  "costs": {
    "grand_totals": {
      "input_tokens": 4370,
      "output_tokens": 2156,
      "cost": 0.018765
    },
    "phases": {
      "generation": {"cost": 0.008234},
      "qa": {"cost": 0.003456},
      "gran_sabio": {"cost": 0.005678}
    }
  }
}
```

For execution timing and per-call visibility, use `show_query_stats`:

```json
{
  "show_query_stats": 3,
  "prompt": "..."
}
```

`show_query_stats=1` returns phase/model/provider aggregates, `2` adds iteration and layer detail, and `3` adds prompt-free per-call rows with duration, tokens, provider, model, finish reason, and cost. A per-call `cost_basis` says whether `estimated_cost_usd` is the amount the provider reported as billed (`provider_billed`, OpenRouter's `usage.cost`, plus the upstream charge for BYOK requests) or a `catalog_estimate` from the model's `pricing` block; a call with neither leaves the cost `null`, and any such call keeps the aggregate cost `null` as well. The OpenRouter sync writes each catalog rate (`input_per_million`, `output_per_million`, `cached_input_per_million`, `cache_write_per_million`, and the `long_context` override above its `threshold_tokens`) only when OpenRouter lists it; a router model priced per routed request (OpenRouter lists `-1`) therefore has no catalog rate and stays `null` unless the call reported its billed cost. Local spans such as consensus and smart-edit timing are included without increasing the LLM call count.

`api_equivalent_cost_usd` adds a separate comparison to each call and to all
cost aggregates in `query_stats`, `costs`, and the debugger's `usage` summary.
For paid API calls it equals their own `estimated_cost_usd`, including a
provider-billed amount; `api_equivalent_model` is their own model. For personal
subscriptions it uses the explicit mapping above, with the same input, output,
cache and long-context pricing rules. For local models (Ollama, llama.cpp and
registered local endpoints), or an unmapped subscription, both fields are
`null`. Missing token counts or a required tariff also leave the cost `null`,
while retaining a known mapped model. A known zero remains zero.

Any unknown contributing call makes the equivalent aggregate `null`;
`known_totals.api_equivalent_cost_usd` retains the sum of known comparison costs
or `null` if none are known. These fields also survive cancellation and late
usage receipts. They do not affect provider budgets, balance charges, or the
existing `cost` / `estimated_cost_usd` fields: subscription API spend stays $0
with `cost_basis=catalog_estimate` and `billing_mode=subscription`.

Unreported token counts and costs are `null` (`unknown` in the text cost block), rather than zero. An aggregate is unavailable when a contributing call lacks the corresponding measurement; measured zero remains zero. A provider-reported total can still be available when its input/output breakdown is not.

Both reports also include `known_totals`: the sum of available token measurements
and costs, even when another call has missing data. Its `total_tokens` uses each
reported total, or the available input/output counts when that total is missing.
These are partial subtotals, not a replacement for a complete bill. A field with
no measurements remains `null`; `known_totals.cost` is in USD and retains the
same provider-billed/catalog-estimate basis as the underlying calls.

Cancelling a session or project preserves the usage already received from
providers, including earlier iterations and QA. `GET /result/{session_id}`
returns that cancelled result; session `/stop` and `/pause` responses also
include it as `final_result`. Cancellation reports carry `partial: true` in
`costs` and `query_stats`, because the interrupted call may never supply its
final token counts. Later result reads pick up any receipts recorded during
cleanup. The debugger stores the cancelled result and its available cost
summary. No tokens are estimated from partial text, and no extra generation
is run to recover usage. If no usage receipt was recorded, there is no token
summary to return. Explicit `show_query_costs=0` / `show_query_stats=0` still
opt out; cancelled content is kept separate from these accounting snapshots.

The synchronous and asynchronous SDKs keep raising
`GranSabioGenerationCancelled`, which now retains the result in `result`
(also available through `details`):

```python
try:
    result = client.wait_for_result(session_id)
except GranSabioGenerationCancelled as exc:
    costs = (exc.result or {}).get("costs", {})
    known_tokens = costs.get("known_totals", {}).get("total_tokens")
```

---

## About the Name

### From BioAI to Gran Sabio

This project was originally called **BioAI Unified** - "Bio" for biography (its first use case was validating AI-generated biographies) and "Unified" because it brought together multiple AI providers into a single, coherent QA system.

However, "BioAI" consistently caused confusion. People assumed this was a biomedical or bioinformatics tool, expecting features for DNA analysis or drug discovery. The name created friction before the tool could even be evaluated.

### Why "Gran Sabio LLM"?

The new name directly reflects what makes this engine unique:

**"Gran Sabio"** (Spanish for "Great Sage") is not just a brand - it's a core architectural component. When multiple AI models disagree during quality evaluation, a premium reasoning model called the **Gran Sabio** (the wise arbiter) steps in to make the final decision. This concept of a "council of sages" deliberating on content quality is central to how the system works.

**"LLM"** (Large Language Model) clarifies that this is AI infrastructure for text generation - not a fantasy game, not biomedicine, but a practical tool for orchestrating language models.

The result: a name that immediately tells you what you're getting - an AI content pipeline with a wise, multi-model arbitration system at its heart.

> *Previous name: BioAI Unified (2024). Rebranded to Gran Sabio LLM in January 2025.*

---

## Stay Updated

This project is actively developed. If you find it useful:

- **Star this repo** to follow updates and new features
- **Follow me on social media** for development insights, AI tips, and product announcements

Find my social links on my [GitHub profile](https://github.com/jordicor).

---

## License

The project declares MIT licensing. This source snapshot does not include a
standalone license text.

---

<p align="center">
  <strong>Trust your AI output.</strong><br>
  <em>Let multiple models validate before you ship.</em>
</p>
