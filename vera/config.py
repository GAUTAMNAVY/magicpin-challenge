"""Runtime configuration for the Vera bot.

Everything is env-overridable so the same image can be deployed with a
different model / team identity without code changes.
"""

from __future__ import annotations

import os


# ---- LLM provider ---------------------------------------------------------

def _keys(*env_names: str) -> list:
    """Collect keys from the given env vars. Supports comma-separated pools
    (e.g. GROQ_API_KEYS=k1,k2) plus the singular fallback. De-duped, order kept.
    """
    out, seen = [], set()
    for name in env_names:
        for k in (os.environ.get(name, "") or "").split(","):
            k = k.strip()
            if k and k not in seen:
                seen.add(k)
                out.append(k)
    return out


GEMINI_KEYS = _keys("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY")
GROQ_KEYS = _keys("GROQ_API_KEYS", "GROQ_API_KEY")
CEREBRAS_KEYS = _keys("CEREBRAS_API_KEYS", "CEREBRAS_API_KEY")
OPENROUTER_KEYS = _keys("OPENROUTER_API_KEYS", "OPENROUTER_API_KEY")
ANTHROPIC_KEYS = _keys("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

# Back-compat single-key aliases (first key of each pool).
GEMINI_KEY = GEMINI_KEYS[0] if GEMINI_KEYS else None
GROQ_KEY = GROQ_KEYS[0] if GROQ_KEYS else None
ANTHROPIC_KEY = ANTHROPIC_KEYS[0] if ANTHROPIC_KEYS else None

# When a key/provider gets rate-limited, skip it for this many seconds (a
# circuit breaker) so calls route straight to a healthy key/provider instead of
# wasting the retry budget. A server Retry-After (when present) overrides this.
RATE_LIMIT_COOLDOWN = float(os.environ.get("VERA_RATE_LIMIT_COOLDOWN", "12"))
ERROR_COOLDOWN = float(os.environ.get("VERA_ERROR_COOLDOWN", "8"))

# Keys to try per provider within a single compose call (0 = all keys in the
# pool). Using the whole pool per request means a per-key rate limit doesn't
# force a template unless every key is exhausted.
MAX_KEYS_PER_CALL = int(os.environ.get("VERA_MAX_KEYS_PER_CALL", "0"))


def _auto_provider() -> str:
    explicit = os.environ.get("VERA_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    if GROQ_KEYS:
        return "groq"
    if CEREBRAS_KEYS:
        return "cerebras"
    if GEMINI_KEYS:
        return "gemini"
    if OPENROUTER_KEYS:
        return "openrouter"
    if ANTHROPIC_KEYS:
        return "anthropic"
    return "gemini"  # default target; falls back to templates if no key


# Primary composer: "gemini" (free tier, recommended) | "anthropic" | "groq".
PROVIDER = _auto_provider()

# Automatic failover order: whenever a primary call fails (e.g. a free-tier
# rate limit), the next provider that has a key is tried before dropping to
# the deterministic template. Groq is the natural failover — much higher free
# RPM and very fast. Override with VERA_FAILOVER="groq,anthropic".
_FAILOVER_ENV = os.environ.get("VERA_FAILOVER")


def _provider_chain() -> list:
    chain = [PROVIDER]
    extras = ([p.strip().lower() for p in _FAILOVER_ENV.split(",") if p.strip()]
              if _FAILOVER_ENV else
              ["groq", "cerebras", "gemini", "openrouter", "anthropic"])
    keyed = {"gemini": GEMINI_KEYS, "anthropic": ANTHROPIC_KEYS, "groq": GROQ_KEYS,
             "cerebras": CEREBRAS_KEYS, "openrouter": OPENROUTER_KEYS}
    for p in extras:
        if p not in chain and keyed.get(p):
            chain.append(p)
    return chain


PROVIDER_CHAIN = _provider_chain()

# Anthropic model (used only when PROVIDER=anthropic).
ANTHROPIC_MODEL = os.environ.get("VERA_MODEL", "claude-opus-4-8")

# Gemini model. 2.5-flash is the best free-tier balance; set
# VERA_GEMINI_MODEL=gemini-2.0-flash for a separate/larger free quota.
GEMINI_MODEL = os.environ.get("VERA_GEMINI_MODEL", "gemini-2.5-flash")

# Groq model (OpenAI-compatible). Llama 3.3 70B is a strong, fast default.
GROQ_MODEL = os.environ.get("VERA_GROQ_MODEL", "llama-3.3-70b-versatile")

# Cerebras (OpenAI-compatible, very fast, generous free tier — independent quota).
CEREBRAS_MODEL = os.environ.get("VERA_CEREBRAS_MODEL", "llama-3.3-70b")

# OpenRouter (OpenAI-compatible aggregator; free models end in ":free").
OPENROUTER_MODEL = os.environ.get(
    "VERA_OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

_MODEL_BY_PROVIDER = {
    "gemini": GEMINI_MODEL, "anthropic": ANTHROPIC_MODEL, "groq": GROQ_MODEL,
    "cerebras": CEREBRAS_MODEL, "openrouter": OPENROUTER_MODEL,
}
# Model string reported on /v1/metadata for the active primary provider.
MODEL = _MODEL_BY_PROVIDER.get(PROVIDER, GEMINI_MODEL)

# Effort (Anthropic only): trades latency for depth.
EFFORT = os.environ.get("VERA_EFFORT", "medium")

# Per-call ceiling (seconds). The judge gives 30s for /tick and /reply; we
# stay well under so a slow call never blocks the whole batch.
LLM_TIMEOUT = float(os.environ.get("VERA_LLM_TIMEOUT", "22"))

# Max concurrent LLM calls while composing a single tick's actions. Kept low so
# a tick's composes don't spike the free-tier per-second/token budget at once.
TICK_CONCURRENCY = int(os.environ.get("VERA_TICK_CONCURRENCY", "3"))

# Cap on proactive actions per tick (judge caps at 20). Kept modest so a single
# tick's composes fit the free-tier per-minute token budget; raise it when you
# have more independent quota (more providers / different-account keys).
MAX_ACTIONS_PER_TICK = int(os.environ.get("VERA_MAX_ACTIONS_PER_TICK", "6"))

# WhatsApp messages are short; a smaller cap keeps token usage (and the per-
# minute budget) low without truncating real output.
MAX_OUTPUT_TOKENS = int(os.environ.get("VERA_MAX_TOKENS", "700"))

# Hard wall-clock budget for a single /tick. Whatever composed within this
# window is returned; the rest is dropped (never times the judge out).
TICK_DEADLINE = float(os.environ.get("VERA_TICK_DEADLINE", "20"))

# Optional active liveness probing for /v1/status. 0 = off (default): provider
# health is tracked passively from real traffic, which costs no extra quota.
# Set to e.g. 120 to actively probe every 120s during idle periods.
HEALTH_PROBE_SECONDS = float(os.environ.get("VERA_HEALTH_PROBE_SECONDS", "0"))


# ---- Bot identity (surfaced on /v1/metadata) ------------------------------

TEAM_NAME = os.environ.get("VERA_TEAM_NAME", "Team Vera")
TEAM_MEMBERS = [
    m.strip()
    for m in os.environ.get("VERA_TEAM_MEMBERS", "").split(",")
    if m.strip()
] or ["Vera"]
CONTACT_EMAIL = os.environ.get("VERA_CONTACT_EMAIL", "bubuanddudu103@gmail.com")

APPROACH = os.environ.get(
    "VERA_APPROACH",
    "4-context composer: trigger-kind routing + reference resolution over "
    "category digest/offers, structured-output LLM composition with post-hoc "
    "validation (no-URL, single-CTA, language-match), stateful multi-turn "
    "handler with auto-reply / intent-transition / graceful-exit routing.",
)
