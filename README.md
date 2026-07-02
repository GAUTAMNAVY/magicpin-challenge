# Vera — merchant AI assistant (magicpin challenge submission)

A stateful WhatsApp engagement bot built on the 4-context composition framework
(**category · merchant · trigger · customer**). It exposes the 5-endpoint HTTP
contract for the judge harness **and** the `compose()` function from the brief.

## Run it

The composer is provider-pluggable. Default is **Google Gemini** (free tier,
no extra package — stdlib HTTP); Anthropic/Claude is also supported.

```bash
pip install -r requirements.txt
cp .env.example .env        # then paste your key(s) — auto-loaded at startup
uvicorn bot:app --host 0.0.0.0 --port 8080     # public URL -> submission portal
```

Keys go in `.env` (loaded automatically, no `export` needed). For the free
run we recommend **both** a Groq key (primary — fast, higher RPM) and a Gemini
key (failover), which is the shipped default (`VERA_PROVIDER=groq`,
`VERA_FAILOVER=gemini`). Either key alone also works.

Regenerate the 30-line submission file:

```bash
python generate_submission.py                  # -> submission.jsonl
```

Provider is auto-detected from whichever key is set (`GEMINI_API_KEY` →
Gemini, `GROQ_API_KEY` → Groq, `ANTHROPIC_API_KEY` → Claude); force with
`VERA_PROVIDER`.

### Provider uptime endpoint

`GET /v1/status` reports each LLM provider's health (state up/degraded/down,
uptime %, success %, last latency, consecutive failures). It's tracked
**passively** from real composition traffic — plus an optional background probe
(`VERA_HEALTH_PROBE_SECONDS`) — and served from a cached snapshot, so it never
blocks on an upstream call and responds in **< 1 ms even when a provider is
fully down** (design target: < 200 ms). `degraded` distinguishes a rate-limited
(reachable) provider from a `down` (failing) one.

### Rate limits & failover (important for the live judged run)

Free-tier providers rate-limit under burst load. Four mechanisms keep the LLM
composer *up* (minimising fallback "downtime"):

1. **Provider chain / failover** — `VERA_PROVIDER` primary, `VERA_FAILOVER`
   next; a failed primary immediately tries the next provider.
2. **Circuit breaker** — a key that rate-limits (or errors) is put in a short
   cooldown (`VERA_RATE_LIMIT_COOLDOWN`, default 20s) and *skipped*, so calls
   route straight to a healthy key/provider instead of burning the retry budget
   on a throttled one. This is the main latency win under load.
3. **Fast-fail** — one HTTP attempt per key (no long back-off sleeps); the
   breaker + failover provide resilience instead of in-call retries.
4. **Key pools** — set `GROQ_API_KEYS=k1,k2,k3` (and/or `GEMINI_API_KEYS=...`)
   to rotate multiple free keys round-robin, multiplying free-tier quota. Each
   key has its own cooldown.

`GET /v1/status` exposes the live state (per-provider up/degraded/down + how
many keys are currently cooling). Also tune `VERA_MAX_ACTIONS_PER_TICK` to cap
concurrent composes per tick.

## Approach

- **Reference resolution first (`vera/references.py`).** Before any LLM call, the
  four raw contexts are joined into a grounded fact sheet: the trigger's
  `payload.top_item_id` is resolved against `category.digest[]`, performance is
  compared to `peer_stats`, active offers and real booking slots are extracted,
  language preference is derived. Every number the bot can emit is traceable to
  an input, which is what kills hallucination and drives the *specificity* and
  *merchant-fit* scores.
- **Trigger-kind routing.** Each `trigger.kind` carries its own framing hint
  (research-digest → cite-and-offer, perf-dip → calm reframe, curious-ask →
  ask-the-merchant, recall-due → customer-facing booking, …), so a compliance
  alert never sounds like a promo.
- **Structured-output composition (`vera/composer.py` + `prompts.py`).** One
  LLM call (Gemini or Claude, JSON output) writes `body / cta / rationale` under a
  system prompt that encodes the rubric, the compulsion levers, and the
  anti-patterns. `send_as` and `suppression_key` are decided in code, not by the
  model. Output is sanitised (URL-stripped, CTA validated). The provider lives
  behind `vera/llm.py`, so prompts/routing/multi-turn are provider-agnostic.
- **Stateful multi-turn (`vera/conversation.py`).** A fast deterministic
  classifier owns the moves the replay test probes — auto-reply detection
  (canned-phrase + repetition → nudge → wait → end), intent transition (commit →
  switch to action, guarded so it never re-qualifies), graceful exit on
  opt-out/hostility, off-topic redirect — while the LLM writes free-form reply
  bodies for normal turns. Anti-repetition is enforced per conversation.
- **Adaptive context.** The store is version-aware and idempotent on
  `(scope, context_id, version)`; higher versions replace atomically, so
  mid-test injections (new digest items, updated performance, new
  customers/triggers) are picked up on the next send with no code path change.
- **Resilience.** No API key / SDK / a failed call ⇒ a deterministic grounded
  template composer keeps every endpoint working (the committed `submission.jsonl`
  was built this way; regenerate with a key for full quality). Ticks compose
  concurrently under a semaphore and stay well inside the 30 s budget.

## Tradeoffs

- **Determinism vs. richness.** Determinism comes from `temperature=0` (Gemini) /
  structured output + low effort (Claude) plus a fully-specified fact sheet, so
  the same inputs give near-identical output for like-for-like judging.
- **Rules vs. LLM for turns.** The replay behaviours are rule-gated for
  reliability (a model occasionally re-qualifies after "yes"); nuance-heavy
  bodies are left to the LLM. Slightly less "smart" on edge phrasings, far more
  reliable on the graded ones.
- **Restraint.** Ticks de-dup on `suppression_key` and cap per-tick actions —
  the bot would rather stay silent than spam.

## What extra context would have helped most

1. **Real open slots / live inventory** per merchant (only recall/booking
   triggers carry them) — would unlock specific customer-facing CTAs everywhere.
2. **Structured `conversation_history` engagement outcomes** (what worked/failed
   before) to tune tone and avoid repeating a losing angle.
3. **Locality demand signals** (the "6,777 missed searches in Sector 14" shape)
   as first-class fields — the strongest loss-aversion hook, currently only
   implicit.
4. **Per-merchant customer language distribution** to pick Hinglish vs. English
   with more confidence than the binary `languages` flag.
