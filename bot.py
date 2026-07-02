"""Vera bot — HTTP service (challenge testing contract) + `compose` entrypoint.

Endpoints (all JSON, UTF-8):
    POST /v1/context   — idempotent, version-aware context push
    POST /v1/tick      — proactive composition; returns actions[]
    POST /v1/reply     — multi-turn reply handling (send / wait / end)
    GET  /v1/healthz   — liveness + loaded-context counts
    GET  /v1/metadata  — bot identity
    POST /v1/teardown  — optional: wipe state at end of test

Run: `uvicorn bot:app --host 0.0.0.0 --port 8080`

`compose(category, merchant, trigger, customer)` is also importable directly
(the challenge-brief §7.1 contract) and re-exported here.
"""

from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from vera import __version__, config, llm
from vera.composer import compose, compose_full  # noqa: F401 (re-export compose)
from vera.context_store import ContextStore
from vera.conversation import ConversationManager
from vera.health import HEALTH

app = FastAPI(title="Vera", version=__version__)

_START = time.time()
STORE = ContextStore()
CONVOS = ConversationManager(store=STORE)

# Seed provider health slots so /v1/status lists them before any traffic, and
# start the optional background prober (off unless VERA_HEALTH_PROBE_SECONDS>0).
HEALTH.seed(config.PROVIDER_CHAIN)


@app.on_event("startup")
async def _startup() -> None:
    llm.start_prober()

# Global de-dup of proactive sends across the whole test window.
_SENT_SUPPRESSION: set = set()
_SENT_CONVERSATIONS: set = set()
_sem = asyncio.Semaphore(config.TICK_CONCURRENCY)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Liveness / identity
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {"status": "ok", "service": "vera"}


@app.get("/v1/healthz")
async def healthz() -> Dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - _START),
        "contexts_loaded": STORE.counts(),
        "llm": llm.status(),
    }


@app.get("/v1/status")
async def status() -> Dict[str, Any]:
    """Provider uptime/health — served from a cached snapshot, never blocks on
    an upstream call, so it responds in well under 200 ms even when a provider
    is fully down. Health is tracked passively from real composition traffic
    (plus optional background probing).
    """
    t0 = time.perf_counter()
    providers = HEALTH.snapshot(config.PROVIDER_CHAIN)
    # Overall = up if any provider in the chain is currently usable.
    states = [p["state"] for p in providers.values()]
    overall = ("up" if "up" in states
               else "degraded" if "degraded" in states
               else "down" if "down" in states
               else "unknown")
    return {
        "status": overall,
        "now": _now_iso(),
        "uptime_seconds": int(time.time() - _START),
        "primary": config.PROVIDER,
        "chain": config.PROVIDER_CHAIN,
        "active_probe": config.HEALTH_PROBE_SECONDS > 0,
        "key_pools": llm.pool_status(),   # keys + how many are in cooldown
        "providers": providers,
        "response_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


@app.get("/v1/metadata")
async def metadata() -> Dict[str, Any]:
    return {
        "team_name": config.TEAM_NAME,
        "team_members": config.TEAM_MEMBERS,
        "model": config.MODEL,
        "approach": config.APPROACH,
        "contact_email": config.CONTACT_EMAIL,
        "version": __version__,
        "submitted_at": _now_iso(),
    }


# ---------------------------------------------------------------------------
# Context push
# ---------------------------------------------------------------------------

@app.post("/v1/context")
async def push_context(request: Request):
    body = await _json(request)
    if body is None:
        return JSONResponse(status_code=400,
                            content={"accepted": False, "reason": "invalid_json"})

    scope = body.get("scope")
    context_id = body.get("context_id")
    version = body.get("version")
    payload = body.get("payload")

    if not context_id or version is None or payload is None:
        return JSONResponse(status_code=400, content={
            "accepted": False, "reason": "missing_fields",
            "details": "scope, context_id, version, payload are required"})

    result = STORE.put(scope, context_id, version, payload)
    if result["accepted"]:
        return {"accepted": True,
                "ack_id": f"ack_{context_id}_v{version}",
                "stored_at": _now_iso()}
    if result["reason"] == "stale_version":
        return JSONResponse(status_code=409, content={
            "accepted": False, "reason": "stale_version",
            "current_version": result["current_version"]})
    return JSONResponse(status_code=400, content={
        "accepted": False, "reason": result["reason"],
        "details": result.get("details", "")})


# ---------------------------------------------------------------------------
# Tick — proactive composition
# ---------------------------------------------------------------------------

@app.post("/v1/tick")
async def tick(request: Request):
    body = await _json(request) or {}
    trigger_ids = body.get("available_triggers") or []

    # Pick composable, non-suppressed triggers (highest urgency first).
    candidates = []
    for tid in trigger_ids:
        trg = STORE.trigger(tid)
        if not trg:
            continue
        merchant = STORE.merchant(trg.get("merchant_id"))
        if not merchant:
            continue
        category = STORE.category(merchant.get("category_slug"))
        supp = trg.get("suppression_key") or f"{trg.get('kind')}:{trg.get('merchant_id')}"
        if supp in _SENT_SUPPRESSION:
            continue
        candidates.append((tid, trg, merchant, category, supp))

    candidates.sort(key=lambda c: c[1].get("urgency", 0), reverse=True)
    candidates = candidates[: config.MAX_ACTIONS_PER_TICK]

    results: List[Any] = []
    if candidates:
        tasks = [asyncio.ensure_future(_compose_action(*c)) for c in candidates]
        done, pending = await asyncio.wait(tasks, timeout=config.TICK_DEADLINE)
        for task in pending:
            task.cancel()
        for task in done:
            try:
                results.append(task.result())
            except Exception:
                pass

    actions: List[Dict[str, Any]] = []
    seen_pairs: set = set()
    for res in results:
        if not isinstance(res, dict):
            continue
        pair = (res["merchant_id"], res["conversation_id"])
        if pair in seen_pairs or res["conversation_id"] in _SENT_CONVERSATIONS:
            continue
        seen_pairs.add(pair)
        _SENT_CONVERSATIONS.add(res["conversation_id"])
        _SENT_SUPPRESSION.add(res["suppression_key"])
        actions.append(res["action"])
        CONVOS.register_send(res["conversation_id"], res["action"], res.get("facts"))

    return {"actions": actions}


async def _compose_action(tid, trg, merchant, category, supp) -> Optional[Dict[str, Any]]:
    async with _sem:
        customer = STORE.customer(trg.get("customer_id")) if trg.get("customer_id") else None
        try:
            composed = await asyncio.to_thread(
                compose_full, category, merchant, trg, customer)
        except Exception:
            return None

    merchant_id = merchant.get("merchant_id") or trg.get("merchant_id")
    customer_id = trg.get("customer_id")
    conv_id = _conversation_id(merchant_id, tid, customer_id)
    facts = composed.pop("_facts", None)
    display = _display_name(merchant, customer)

    action = {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": composed["send_as"],
        "trigger_id": tid,
        "template_name": f"vera_{trg.get('kind', 'generic')}_v1",
        "template_params": [display, _first_sentence(composed["body"])],
        "body": composed["body"],
        "cta": composed["cta"],
        "suppression_key": composed["suppression_key"],
        "rationale": composed["rationale"],
    }
    return {"action": action, "merchant_id": merchant_id,
            "conversation_id": conv_id, "suppression_key": composed["suppression_key"],
            "facts": facts}


# ---------------------------------------------------------------------------
# Reply — multi-turn
# ---------------------------------------------------------------------------

@app.post("/v1/reply")
async def reply(request: Request):
    body = await _json(request) or {}
    conv_id = body.get("conversation_id") or "conv_unknown"
    out = await asyncio.to_thread(
        CONVOS.handle_reply,
        conv_id,
        body.get("merchant_id"),
        body.get("customer_id"),
        body.get("from_role", "merchant"),
        body.get("message", ""),
        body.get("turn_number", 0),
    )
    # Guarantee a valid, non-empty send.
    if out.get("action") == "send" and not (out.get("body") or "").strip():
        out = {"action": "end",
               "rationale": "Nothing substantive to add; closing gracefully."}
    return out


# ---------------------------------------------------------------------------
# Teardown (optional)
# ---------------------------------------------------------------------------

@app.post("/v1/teardown")
async def teardown():
    STORE.clear()
    _SENT_SUPPRESSION.clear()
    _SENT_CONVERSATIONS.clear()
    global CONVOS
    CONVOS = ConversationManager(store=STORE)
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _json(request: Request) -> Optional[Dict[str, Any]]:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _conversation_id(merchant_id: Optional[str], trigger_id: str,
                     customer_id: Optional[str]) -> str:
    base = customer_id or merchant_id or "mx"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{base}_{trigger_id}").strip("_")
    return f"conv_{slug}"[:120]


def _display_name(merchant: Dict[str, Any], customer: Optional[Dict[str, Any]]) -> str:
    if customer:
        return (customer.get("identity", {}) or {}).get("name") or "there"
    ident = merchant.get("identity", {}) or {}
    return ident.get("owner_first_name") or ident.get("name") or "there"


def _first_sentence(body: str) -> str:
    body = (body or "").strip()
    m = re.split(r"(?<=[.!?])\s", body, maxsplit=1)
    return (m[0] if m else body)[:160]
