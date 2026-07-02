"""Composition engine.

`compose_full` resolves the 4 contexts to a fact sheet, runs the LLM composer
with structured output, validates/repairs the result, and falls back to a
grounded template when the LLM is unavailable. `compose` is the public
challenge-brief entrypoint.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from . import llm, prompts
from .references import resolve

# Matches bare URLs / links we must never emit in a WhatsApp body.
_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
_BARE_DOMAIN_RE = re.compile(r"\b[a-z0-9.-]+\.(?:com|in|org|net|co)\b\S*", re.IGNORECASE)

_VALID_CTA = set(prompts.CTA_ENUM)

# LLM-result cache keyed by a hash of the exact inputs. Skips the API entirely
# for identical (category, merchant, trigger, customer) tuples -> fewer calls,
# less rate-limiting, faster ticks. Only successful LLM results are cached
# (never templates, so a later retry can still upgrade a fallback).
_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_CACHE_MAX = 4000
_cache_lock = threading.Lock()


def _cache_key(*objs) -> Optional[str]:
    try:
        blob = json.dumps(objs, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        return None
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_get(key: Optional[str]) -> Optional[Dict[str, Any]]:
    if not key:
        return None
    with _cache_lock:
        val = _CACHE.get(key)
        if val is not None:
            _CACHE.move_to_end(key)
            return dict(val)
    return None


def _cache_put(key: Optional[str], value: Dict[str, Any]) -> None:
    if not key:
        return
    with _cache_lock:
        _CACHE[key] = dict(value)
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)


def compose_full(category: Optional[Dict[str, Any]],
                 merchant: Optional[Dict[str, Any]],
                 trigger: Optional[Dict[str, Any]],
                 customer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return {body, cta, send_as, suppression_key, rationale} (+ facts). Never
    raises — any internal failure degrades to a safe grounded/minimal message.
    """
    try:
        return _compose_full_inner(category, merchant, trigger, customer)
    except Exception:
        return _safe_minimal(category, merchant, trigger, customer)


def _compose_full_inner(category, merchant, trigger, customer) -> Dict[str, Any]:
    facts = resolve(category, merchant, trigger, customer)
    send_as = facts.get("send_as", "vera")
    suppression_key = _suppression_key(trigger, merchant, customer)

    result: Optional[Dict[str, Any]] = None
    source = "fallback"

    key = _cache_key(category, merchant, trigger, customer)
    cached = _cache_get(key)
    if cached is not None:
        result, source = cached, "cache"
    else:
        system, user, schema = prompts.build_compose(facts)
        raw = llm.complete_json(system, user, schema)
        if raw and isinstance(raw.get("body"), str) and raw["body"].strip():
            result = {
                "body": raw["body"],
                "cta": raw.get("cta", "open_ended"),
                "rationale": raw.get("rationale", ""),
            }
            source = "llm"
            _cache_put(key, result)

    if result is None:
        result = _fallback(facts)

    body = _sanitize_body(result["body"])
    cta = result.get("cta") if result.get("cta") in _VALID_CTA else "open_ended"

    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": result.get("rationale") or "Composed from category+merchant+trigger.",
        "_facts": facts,
        "_source": source,
    }


def compose(category: Dict[str, Any], merchant: Dict[str, Any],
            trigger: Dict[str, Any],
            customer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Challenge-brief entrypoint. Deterministic given the same inputs (LLM runs
    at low temperature via structured output; template fallback is fully
    deterministic).
    """
    out = compose_full(category, merchant, trigger, customer)
    out.pop("_facts", None)
    out.pop("_source", None)
    return out


def _safe_minimal(category, merchant, trigger, customer) -> Dict[str, Any]:
    """Last-resort composer that cannot raise, for hostile/malformed inputs."""
    name = "there"
    send_as = "vera"
    try:
        ident = ((merchant or {}).get("identity") or {})
        name = ident.get("owner_first_name") or ident.get("name") or "there"
        if customer:
            cname = ((customer or {}).get("identity") or {}).get("name")
            name = cname or name
            send_as = "merchant_on_behalf"
    except Exception:
        pass
    try:
        suppression_key = _suppression_key(trigger, merchant, customer)
    except Exception:
        suppression_key = "msg:unknown"
    return {
        "body": f"Hi {name}, quick one from Vera — want me to take the next step for you?",
        "cta": "binary_yes_no",
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": "Safe minimal message (input could not be fully resolved).",
        "_facts": None,
        "_source": "fallback",
    }


# ---------------------------------------------------------------------------
# Validation / sanitisation
# ---------------------------------------------------------------------------

def _sanitize_body(body: str) -> str:
    body = _URL_RE.sub("", body or "")
    body = _BARE_DOMAIN_RE.sub("", body)
    # collapse whitespace introduced by stripping
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def _suppression_key(trigger: Optional[Dict[str, Any]],
                     merchant: Optional[Dict[str, Any]],
                     customer: Optional[Dict[str, Any]]) -> str:
    if trigger and trigger.get("suppression_key"):
        return trigger["suppression_key"]
    kind = (trigger or {}).get("kind", "msg")
    if customer and customer.get("customer_id"):
        return f"{kind}:{customer['customer_id']}"
    mid = (merchant or {}).get("merchant_id") or (trigger or {}).get("merchant_id", "unknown")
    return f"{kind}:{mid}"


# ---------------------------------------------------------------------------
# Deterministic fallback composer (used when the LLM is unavailable)
# ---------------------------------------------------------------------------

def _fallback(facts: Dict[str, Any]) -> Dict[str, Any]:
    m = facts.get("merchant", {}) or {}
    name = m.get("owner_first_name") or _short_name(m.get("name")) or "there"
    kind = facts.get("trigger", {}).get("kind", "")
    send_as = facts.get("send_as", "vera")

    if send_as == "merchant_on_behalf":
        return _fallback_customer(facts, name)

    digest = facts.get("resolved_digest_item")
    perf = facts.get("performance", {}) or {}
    peer = facts.get("peer_comparison", {}) or {}
    offers = facts.get("offers_active", []) or []
    active_offer = offers[0]["title"] if offers else None

    if kind in ("research_digest",) and digest:
        src = digest.get("source", "")
        title = digest.get("title", "a new finding")
        body = (f"Hi Dr. {name}, {title}"
                + (f" — {src}." if src else "."))
        summary = digest.get("summary")
        if summary:
            body += f" {summary}"
        body += " Want me to pull the full item + draft a note you can share?"
        return {"body": body, "cta": "open_ended",
                "rationale": f"Research digest anchored on {src or 'the cited item'}; "
                             "reciprocity + curiosity, open-ended CTA."}

    if kind in ("regulation_change", "supply_alert") and digest:
        body = (f"Hi {name}, heads-up: {digest.get('title', 'a compliance change')}"
                + (f" ({digest.get('source')})." if digest.get("source") else "."))
        if digest.get("actionable"):
            body += f" Action: {digest['actionable']}."
        body += " Want me to draft the steps + a customer note?"
        return {"body": body, "cta": "binary_yes_no",
                "rationale": "Compliance heads-up with source + concrete action; "
                             "reciprocity, single yes/no CTA."}

    if kind in ("perf_spike", "perf_dip", "seasonal_perf_dip"):
        delta = (perf.get("delta_7d") or {})
        views = perf.get("views")
        d = delta.get("views_pct")
        move = "views" if d is not None else "traffic"
        dtxt = f"{'+' if (d or 0) >= 0 else ''}{round((d or 0)*100)}% w/w" if d is not None else ""
        body = f"Hi {name}, your {move} moved {dtxt}".strip().rstrip(",") + "."
        if peer.get("ctr_vs_peer") == "below":
            body += f" Your CTR {peer.get('merchant_ctr_pct')} is below the peer median {peer.get('peer_median_ctr_pct')}."
        body += " Want me to draft one move to act on it this week?"
        return {"body": body, "cta": "binary_yes_no",
                "rationale": "Exact performance delta + peer anchor; single action CTA."}

    if kind == "curious_ask_due":
        biz = _short_name(m.get("name")) or "your place"
        body = (f"Hi {name}! Quick one — what's the most-asked service at {biz} "
                "this week? I'll turn your answer into a Google post + a short "
                "WhatsApp reply you can reuse. 5 min.")
        return {"body": body, "cta": "open_ended",
                "rationale": "Ask-the-merchant lever + reciprocity (post + reply drafted)."}

    # generic grounded fallback
    hook = None
    if active_offer:
        hook = f"your active '{active_offer}'"
    elif peer.get("ctr_vs_peer") == "below":
        hook = f"your CTR {peer.get('merchant_ctr_pct')} vs peer {peer.get('peer_median_ctr_pct')}"
    body = f"Hi {name}, quick nudge"
    if hook:
        body += f" on {hook}"
    body += ". Want me to draft the next step for you?"
    return {"body": body, "cta": "binary_yes_no",
            "rationale": "Grounded nudge with reciprocity + single yes/no CTA."}


def _fallback_customer(facts: Dict[str, Any], _name: str) -> Dict[str, Any]:
    cust = facts.get("customer", {}) or {}
    cname = cust.get("name") or "there"
    m = facts.get("merchant", {}) or {}
    biz = _short_name(m.get("name")) or "our clinic"
    slots = facts.get("available_slots", []) or []
    offers = facts.get("offers_active", []) or []
    offer = offers[0]["title"] if offers else None
    payload = facts.get("trigger", {}).get("payload", {}) or {}

    parts = [f"Hi {cname}, {biz} here."]
    if payload.get("service_due"):
        parts.append(f"Your {payload['service_due'].replace('_', ' ')} is due.")
    if slots:
        labels = " or ".join(s.get("label", "") for s in slots[:2] if s.get("label"))
        if labels:
            parts.append(f"Slots ready: {labels}.")
    if offer:
        parts.append(f"{offer}.")
    if slots and len(slots) >= 2:
        parts.append("Reply 1 or 2, or tell us a time that works.")
        cta = "multi_choice_slot"
    else:
        parts.append("Reply YES to book.")
        cta = "binary_yes_no"
    return {"body": " ".join(parts), "cta": cta,
            "rationale": "Customer-facing booking on the merchant's behalf; real "
                         "slots/offer, low-friction CTA, sent as merchant_on_behalf."}


def _short_name(full: Optional[str]) -> Optional[str]:
    if not full:
        return None
    # "Dr. Meera's Dental Clinic" -> "Dr. Meera's Dental Clinic" is fine as a
    # business name; for a first-name hook, strip a trailing possessive tail.
    return full
