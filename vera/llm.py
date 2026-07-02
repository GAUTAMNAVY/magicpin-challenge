"""LLM wrapper: pluggable providers, key-pool rotation, circuit breaker.

`complete_json(system, user, schema)` returns a validated dict. Resilience,
tuned to minimise composer downtime under free-tier rate limits:

  * Provider chain (e.g. groq -> gemini): a failed primary immediately yields
    to the next provider.
  * Per-key pools: multiple keys per provider are rotated round-robin.
  * Circuit breaker: a key that rate-limits (or errors) is put in a short
    cooldown and skipped, so calls route straight to a healthy key/provider
    instead of burning the retry budget on a throttled one.
  * Fast-fail: a single HTTP attempt per key (no long back-off sleeps) — the
    breaker + failover provide resilience, not in-call retries.

Every attempt records outcome + latency into `vera.health` for /v1/status.
If no provider is usable, callers fall back to the deterministic template.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from . import config
from .health import HEALTH

_USER_AGENT = "vera-bot/1.0 (+https://magicpin.com)"
_RETRYABLE = {429, 500, 502, 503}


# ---------------------------------------------------------------------------
# Key pool with per-key circuit-breaker cooldown
# ---------------------------------------------------------------------------

class _KeyPool:
    def __init__(self, keys: List[str]) -> None:
        self.keys = list(keys)
        self._i = 0
        self._cool: Dict[str, float] = {}   # key -> cooldown-until (monotonic)
        self._lock = threading.Lock()

    def acquire(self) -> Optional[str]:
        """Next key not in cooldown (round-robin), or None if all cooling."""
        if not self.keys:
            return None
        now = time.monotonic()
        with self._lock:
            n = len(self.keys)
            for _ in range(n):
                k = self.keys[self._i % n]
                self._i += 1
                if self._cool.get(k, 0.0) <= now:
                    return k
        return None

    def penalize(self, key: str, seconds: float) -> None:
        with self._lock:
            self._cool[key] = time.monotonic() + max(1.0, seconds)

    def ready(self) -> bool:
        if not self.keys:
            return False
        now = time.monotonic()
        return any(self._cool.get(k, 0.0) <= now for k in self.keys)

    def cooling(self) -> int:
        now = time.monotonic()
        return sum(1 for k in self.keys if self._cool.get(k, 0.0) > now)


POOLS: Dict[str, _KeyPool] = {
    "gemini": _KeyPool(config.GEMINI_KEYS),
    "groq": _KeyPool(config.GROQ_KEYS),
    "cerebras": _KeyPool(config.CEREBRAS_KEYS),
    "openrouter": _KeyPool(config.OPENROUTER_KEYS),
    "anthropic": _KeyPool(config.ANTHROPIC_KEYS),
}

# Anthropic SDK singleton (built lazily; uses env creds).
_lock = threading.Lock()
_anthropic_client = None
_anthropic_err: Optional[str] = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _provider_ready(prov: str) -> bool:
    if prov == "anthropic":
        return POOLS["anthropic"].ready() and _get_anthropic() is not None
    return prov in POOLS and POOLS[prov].ready()


def _provider_configured(prov: str) -> bool:
    """Has keys at all (ignores cooldown) — used for status/availability."""
    if prov == "anthropic":
        return bool(config.ANTHROPIC_KEYS) and _get_anthropic() is not None
    return bool(POOLS.get(prov) and POOLS[prov].keys)


def available() -> bool:
    return any(_provider_configured(p) for p in config.PROVIDER_CHAIN)


def status() -> str:
    ready = [p for p in config.PROVIDER_CHAIN if _provider_configured(p)]
    if not ready:
        return f"llm:fallback (no key for {'/'.join(config.PROVIDER_CHAIN)})"
    primary = ready[0]
    model = config._MODEL_BY_PROVIDER.get(primary, "?")
    pool = POOLS.get(primary)
    keys = len(pool.keys) if pool else 0
    failover = ",".join(ready[1:]) or "none"
    return f"llm:ready ({primary}:{model} x{keys}key; failover={failover})"


def pool_status() -> Dict[str, Dict[str, int]]:
    return {p: {"keys": len(POOLS[p].keys), "cooling": POOLS[p].cooling()}
            for p in POOLS if POOLS[p].keys}


def complete_json(system: str, user: str, schema: Dict[str, Any],
                  timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Try each provider, and within a provider try several of its (non-cooling)
    keys, until one succeeds. This uses the full key pool per request so a
    per-key rate limit doesn't force a template — only exhausting every key of
    every provider does.
    """
    to = config.LLM_TIMEOUT if timeout is None else timeout
    for prov in config.PROVIDER_CHAIN:
        pool = POOLS.get(prov)
        if not pool or not pool.keys:
            continue
        if prov == "anthropic" and _get_anthropic() is None:
            continue
        # How many distinct keys to try for this provider on this call.
        budget = config.MAX_KEYS_PER_CALL or len(pool.keys)
        attempts = min(budget, len(pool.keys))
        for _ in range(attempts):
            key = pool.acquire()
            if key is None:
                break  # all this provider's keys are cooling -> next provider
            out = _dispatch(prov, key, system, user, schema, to)
            if out is not None:
                return out
    return None


def _dispatch(prov: str, key: str, system: str, user: str,
              schema: Dict[str, Any], to: float) -> Optional[Dict[str, Any]]:
    start = time.monotonic()
    if prov == "gemini":
        out, outcome, retry_after = _gemini_json(system, user, key, to)
    elif prov in _OPENAI_COMPAT:
        cfg = _OPENAI_COMPAT[prov]
        out, outcome, retry_after = _openai_chat_json(
            cfg["url"], cfg["model"](), key, system, user, to,
            json_mode=cfg["json_mode"], extra_headers=cfg.get("headers"))
    elif prov == "anthropic":
        out, outcome, retry_after = _anthropic_json(system, user, schema, to)
    else:
        return None
    HEALTH.record(prov, outcome, (time.monotonic() - start) * 1000)
    if outcome == "rate_limited":
        POOLS[prov].penalize(key, retry_after or config.RATE_LIMIT_COOLDOWN)
    elif outcome == "error":
        POOLS[prov].penalize(key, config.ERROR_COOLDOWN)
    return out


# ---------------------------------------------------------------------------
# Optional background prober (off by default)
# ---------------------------------------------------------------------------

def probe(provider: str, timeout: float = 8.0) -> None:
    if provider not in POOLS:
        return
    key = POOLS[provider].acquire()
    if key is None or (provider == "anthropic" and _get_anthropic() is None):
        return
    _dispatch(provider, key, "Reply with a JSON object.",
              'Return the JSON object {"ok": true}.', {"type": "object"}, timeout)


def start_prober() -> None:
    interval = config.HEALTH_PROBE_SECONDS
    if interval <= 0:
        return

    def _loop() -> None:
        while True:
            for prov in config.PROVIDER_CHAIN:
                try:
                    probe(prov)
                except Exception:
                    pass
            time.sleep(interval)

    threading.Thread(target=_loop, name="vera-health-prober", daemon=True).start()


# ---------------------------------------------------------------------------
# Gemini (free tier) — stdlib HTTP, single fast attempt
# ---------------------------------------------------------------------------

_GEMINI_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
               "{model}:generateContent?key={key}")


def _gemini_json(system: str, user: str, key: str,
                 to: float) -> Tuple[Optional[Dict[str, Any]], str, float]:
    gen_cfg: Dict[str, Any] = {
        "responseMimeType": "application/json",
        "temperature": 0,
        "maxOutputTokens": max(2048, config.MAX_OUTPUT_TOKENS),
    }
    with_think = dict(gen_cfg)
    with_think["thinkingConfig"] = {"thinkingBudget": 0}   # disable 2.5 thinking

    status = None
    retry_after = 0.0
    for i, cfg in enumerate((with_think, gen_cfg)):
        status, text, retry_after = _gemini_once(key, system, user, cfg, to)
        if text is not None:
            parsed = _parse_json(text)
            if parsed is not None:
                return parsed, "ok", 0.0
        # Only fall through to the no-thinking config when the first was
        # rejected for a *config* reason (400/404); on 429/5xx it's pointless.
        if not (i == 0 and status in (400, 404)):
            break
    return None, ("rate_limited" if status == 429 else "error"), retry_after


def _gemini_once(key: str, system: str, user: str, gen_cfg: Dict[str, Any],
                 to: float) -> Tuple[Optional[int], Optional[str], float]:
    url = _GEMINI_URL.format(model=config.GEMINI_MODEL, key=key)
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": gen_cfg,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json", "User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=max(1.0, to)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return 200, _gemini_extract_text(body), 0.0
    except urllib.error.HTTPError as exc:
        ra = _parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
        return exc.code, None, ra
    except Exception:
        return None, None, 0.0


def _gemini_extract_text(body: Dict[str, Any]) -> Optional[str]:
    try:
        cands = body.get("candidates") or []
        if not cands:
            return None
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        return text or None
    except Exception:
        return None


def _parse_retry_after(value: Optional[str]) -> float:
    if not value:
        return 0.0
    try:
        return max(0.0, min(float(value), 60.0))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# OpenAI-compatible providers (Groq / Cerebras / OpenRouter) — stdlib HTTP
# ---------------------------------------------------------------------------

_OPENAI_COMPAT: Dict[str, Dict[str, Any]] = {
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions",
             "model": lambda: config.GROQ_MODEL, "json_mode": True},
    "cerebras": {"url": "https://api.cerebras.ai/v1/chat/completions",
                 "model": lambda: config.CEREBRAS_MODEL, "json_mode": True},
    "openrouter": {"url": "https://openrouter.ai/api/v1/chat/completions",
                   "model": lambda: config.OPENROUTER_MODEL, "json_mode": False,
                   "headers": {"HTTP-Referer": "https://magicpin.com",
                               "X-Title": "Vera"}},
}


def _openai_chat_json(url: str, model: str, key: str, system: str, user: str,
                      to: float, json_mode: bool = True,
                      extra_headers: Optional[Dict[str, str]] = None
                      ) -> Tuple[Optional[Dict[str, Any]], str, float]:
    # OpenAI JSON mode requires the literal token "json" in the prompt.
    if "json" not in (system + user).lower():
        user = user + "\n\nRespond with a single JSON object."
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": config.MAX_OUTPUT_TOKENS,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {key}",
               "User-Agent": _USER_AGENT}   # avoid Cloudflare 1010 on default UA
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=max(1.0, to)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = (((body.get("choices") or [{}])[0].get("message") or {})
                .get("content", ""))
        parsed = _parse_json(text)
        return (parsed, "ok", 0.0) if parsed is not None else (None, "error", 0.0)
    except urllib.error.HTTPError as exc:
        ra = _parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
        return None, ("rate_limited" if exc.code == 429 else "error"), ra
    except Exception:
        return None, "error", 0.0


# ---------------------------------------------------------------------------
# Anthropic (Claude) — official SDK
# ---------------------------------------------------------------------------

def _get_anthropic():
    global _anthropic_client, _anthropic_err
    if _anthropic_client is not None or _anthropic_err is not None:
        return _anthropic_client
    with _lock:
        if _anthropic_client is not None or _anthropic_err is not None:
            return _anthropic_client
        try:
            import anthropic  # noqa: WPS433
        except Exception as exc:  # pragma: no cover
            _anthropic_err = f"SDK not importable: {exc}"
            return None
        try:
            _anthropic_client = anthropic.Anthropic(max_retries=0)
        except Exception as exc:  # pragma: no cover
            _anthropic_err = f"client init failed: {exc}"
            return None
    return _anthropic_client


def _anthropic_json(system: str, user: str, schema: Dict[str, Any],
                    to: float) -> Tuple[Optional[Dict[str, Any]], str, float]:
    client = _get_anthropic()
    if client is None:
        return None, "error", 0.0
    try:
        resp = client.with_options(timeout=to).messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=config.MAX_OUTPUT_TOKENS,
            system=system,
            output_config={"effort": config.EFFORT,
                           "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": user}],
        )
    except Exception as exc:
        if _is_rate_limit(exc):
            return None, "rate_limited", _retry_after_of(exc)
        try:
            resp = client.with_options(timeout=to).messages.create(
                model=config.ANTHROPIC_MODEL,
                max_tokens=config.MAX_OUTPUT_TOKENS,
                system=system + "\n\nReturn ONLY a single JSON object, no prose.",
                messages=[{"role": "user", "content": user}],
            )
        except Exception as exc2:
            if _is_rate_limit(exc2):
                return None, "rate_limited", _retry_after_of(exc2)
            return None, "error", 0.0
    text = ""
    try:
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                text = block.text or ""
                break
    except Exception:
        return None, "error", 0.0
    parsed = _parse_json(text)
    return (parsed, "ok", 0.0) if parsed is not None else (None, "error", 0.0)


def _is_rate_limit(exc: Exception) -> bool:
    return (type(exc).__name__ == "RateLimitError"
            or getattr(exc, "status_code", None) == 429)


def _retry_after_of(exc: Exception) -> float:
    try:
        return _parse_retry_after(exc.response.headers.get("retry-after"))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Shared JSON parsing
# ---------------------------------------------------------------------------

def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            return None
    return None
