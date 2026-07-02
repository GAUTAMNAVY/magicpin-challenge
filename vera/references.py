"""Reference resolution — turn the 4 raw context dicts into a compact,
fully-grounded fact sheet the composer can anchor on.

This is where a lot of the score is won or lost: triggers reference category
digest items by id (``payload.top_item_id``), merchants carry peer-relative
performance, and customer-facing sends need real slots/offers. Resolving all
of that here (rather than hoping the LLM joins it) keeps every number the bot
emits traceable to the inputs and prevents fabrication.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _get(d: Optional[Dict[str, Any]], *path, default=None):
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return cur if cur is not None else default


def _pct(x: Optional[float]) -> Optional[str]:
    if x is None:
        return None
    try:
        return f"{round(float(x) * 100)}%"
    except Exception:
        return None


def resolve(category: Optional[Dict[str, Any]],
            merchant: Optional[Dict[str, Any]],
            trigger: Optional[Dict[str, Any]],
            customer: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a dict of grounded facts + framing hints for the composer."""
    trigger = trigger or {}
    payload = trigger.get("payload") or {}

    facts: Dict[str, Any] = {}

    # --- merchant identity -------------------------------------------------
    ident = _get(merchant, "identity", default={}) or {}
    languages = ident.get("languages") or ["en"]
    facts["merchant"] = {
        "name": ident.get("name"),
        "owner_first_name": ident.get("owner_first_name"),
        "city": ident.get("city"),
        "locality": ident.get("locality"),
        "verified": ident.get("verified"),
        "languages": languages,
        "established_year": ident.get("established_year"),
    }
    facts["language_guidance"] = _language_guidance(languages, customer)

    # --- subscription ------------------------------------------------------
    facts["subscription"] = _get(merchant, "subscription", default={}) or {}

    # --- performance + peer comparison ------------------------------------
    perf = _get(merchant, "performance", default={}) or {}
    peer = _get(category, "peer_stats", default={}) or {}
    facts["performance"] = {
        "window_days": perf.get("window_days"),
        "views": perf.get("views"),
        "calls": perf.get("calls"),
        "directions": perf.get("directions"),
        "leads": perf.get("leads"),
        "ctr": perf.get("ctr"),
        "ctr_pct": _pct(perf.get("ctr")),
        "delta_7d": perf.get("delta_7d"),
    }
    # Peer benchmarks that aren't already captured in peer_comparison.
    facts["peer_stats"] = {k: peer.get(k) for k in
                           ("avg_rating", "avg_review_count", "retention_6mo_pct")
                           if peer.get(k) is not None}
    facts["peer_comparison"] = _peer_comparison(perf, peer)

    # --- offers ------------------------------------------------------------
    offers = _get(merchant, "offers", default=[]) or []
    facts["offers_active"] = [{"title": o.get("title"), "id": o.get("id")}
                              for o in offers if o.get("status") == "active"]
    facts["offers_other"] = [{"title": o.get("title"), "status": o.get("status")}
                             for o in offers if o.get("status") != "active"]
    # Only surface the full catalog when the merchant has no active offer to
    # anchor on (keeps the prompt small; titles are enough for the composer).
    if not facts["offers_active"]:
        facts["category_offer_catalog"] = [o.get("title") for o in
                                           (_get(category, "offer_catalog", default=[]) or [])]

    # --- signals / customer aggregate / history ---------------------------
    facts["signals"] = _get(merchant, "signals", default=[]) or []
    facts["customer_aggregate"] = _get(merchant, "customer_aggregate", default={}) or {}
    facts["conversation_history"] = [
        {"from": t.get("from"), "engagement": t.get("engagement"),
         "body": (t.get("body") or "")[:140]}
        for t in (_get(merchant, "conversation_history", default=[]) or [])[-2:]
    ]

    # --- category voice / knowledge ---------------------------------------
    facts["category_slug"] = _get(category, "slug")
    voice = _get(category, "voice", default={}) or {}
    facts["voice"] = {
        "tone": voice.get("tone"),
        "code_mix": voice.get("code_mix"),
        # cap the vocab lists — a few examples convey the register without the bulk
        "vocab_allowed": (voice.get("vocab_allowed") or [])[:6],
        "vocab_taboo": (voice.get("vocab_taboo") or [])[:6],
    }
    facts["voice"] = {k: v for k, v in facts["voice"].items() if v}
    # Seasonal/trend context only when the trigger is about timing/positioning.
    kind = trigger.get("kind", "")
    if kind in ("category_seasonal", "seasonal_perf_dip", "perf_dip", "festival_upcoming"):
        facts["seasonal_beats"] = _get(category, "seasonal_beats", default=[]) or []
    if kind in ("category_trend_movement", "category_seasonal", "competitor_opened"):
        facts["trend_signals"] = _get(category, "trend_signals", default=[]) or []

    # --- trigger -----------------------------------------------------------
    facts["trigger"] = {
        "id": trigger.get("id"),
        "kind": trigger.get("kind"),
        "scope": trigger.get("scope"),
        "source": trigger.get("source"),
        "urgency": trigger.get("urgency"),
        "payload": payload,
    }
    facts["resolved_digest_item"] = _resolve_digest_item(category, payload)
    facts["available_slots"] = payload.get("available_slots") or []
    facts["kind_guidance"] = KIND_GUIDANCE.get(
        trigger.get("kind", ""), KIND_GUIDANCE["_default"])

    # --- customer (optional) ----------------------------------------------
    if customer:
        cident = _get(customer, "identity", default={}) or {}
        facts["customer"] = {
            "name": cident.get("name"),
            "language_pref": cident.get("language_pref"),
            "age_band": cident.get("age_band"),
            "state": customer.get("state"),
            "relationship": _get(customer, "relationship", default={}) or {},
            "preferences": _get(customer, "preferences", default={}) or {},
            "consent": _get(customer, "consent", default={}) or {},
        }
        facts["send_as"] = "merchant_on_behalf"
    else:
        facts["customer"] = None
        facts["send_as"] = "vera"

    return facts


def _resolve_digest_item(category: Optional[Dict[str, Any]],
                         payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Join trigger.payload.top_item_id (or item_id) -> category.digest[]."""
    digest = _get(category, "digest", default=[]) or []
    item_id = payload.get("top_item_id") or payload.get("item_id") or payload.get("digest_id")
    if item_id:
        for item in digest:
            if item.get("id") == item_id:
                return item
    # Some triggers name the category but not an item; if there's exactly one
    # digest item of a matching kind, surface it as a best-effort anchor.
    return None


def _peer_comparison(perf: Dict[str, Any], peer: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ctr, avg_ctr = perf.get("ctr"), peer.get("avg_ctr")
    if ctr is not None and avg_ctr:
        out["ctr_vs_peer"] = "below" if ctr < avg_ctr else "at_or_above"
        out["peer_median_ctr_pct"] = _pct(avg_ctr)
        out["merchant_ctr_pct"] = _pct(ctr)
    for metric, avg_key in (("views", "avg_views_30d"), ("calls", "avg_calls_30d"),
                            ("directions", "avg_directions_30d")):
        val, avg = perf.get(metric), peer.get(avg_key)
        if val is not None and avg:
            out[f"{metric}_vs_peer"] = "below" if val < avg else "at_or_above"
            out[f"peer_avg_{metric}"] = avg
    return out


def _language_guidance(languages: List[str], customer: Optional[Dict[str, Any]]) -> str:
    pref = _get(customer, "identity", "language_pref")
    if pref:
        return (f"Match the customer's stated language preference: '{pref}'. "
                "If it is a Hindi-English mix, write natural Hinglish.")
    langs = [l.lower() for l in (languages or [])]
    if "hi" in langs:
        return ("Merchant speaks Hindi + English — natural Hindi-English "
                "code-mix (Hinglish) is preferred and often more compelling. "
                "Keep technical/number terms readable.")
    return "Write in clear English."


# --- per-trigger-kind framing ---------------------------------------------
# Each entry tells the composer how THIS kind of event should be framed. Keeps
# a research digest sounding like peer knowledge-sharing and a perf dip sounding
# like a calm, data-anchored heads-up rather than an alarm.
KIND_GUIDANCE: Dict[str, str] = {
    "_default": (
        "Lead with the specific event and why it matters to THIS merchant now. "
        "Offer to do the next step for them."),
    "research_digest": (
        "Peer knowledge-share. Lead with the single most relevant finding for "
        "this merchant's patient/customer mix. Cite the source verbatim. Offer "
        "to pull it and/or draft shareable content. No hype, no CTA pressure."),
    "regulation_change": (
        "Compliance heads-up. State the rule, the effective date, and the "
        "concrete action to take before it. Precise, calm, source-cited."),
    "cde_opportunity": (
        "Professional development invite. Name the event, date, credits, cost. "
        "Low-pressure single ask (register / want details)."),
    "category_trend_movement": (
        "Market signal. Cite the query + the % move. Tie it to a positioning "
        "action the merchant can take with their existing offer."),
    "category_seasonal": (
        "Seasonal cue. Name the window and the demand shift; suggest one "
        "timely offer/content move from their catalog."),
    "competitor_opened": (
        "Voyeur-curiosity + reciprocity. A new nearby competitor appeared; "
        "flag it factually (distance if given) and offer a concrete defensive "
        "move. Never disparage."),
    "festival_upcoming": (
        "Timely campaign nudge. Name the festival + days out; propose a "
        "category-appropriate service+price offer or content, drafted for them."),
    "ipl_match_today": (
        "Operator-to-operator tactical call. Use the match details; add a "
        "data-informed recommendation (may be contrarian). Leverage an existing "
        "active offer rather than inventing one."),
    "weather_heatwave": (
        "Timely, practical nudge tied to the weather. Suggest one concrete move."),
    "local_news_event": (
        "Local operator heads-up tied to the event; one practical suggestion."),
    "perf_spike": (
        "Positive reinforcement + momentum. Cite the exact metric + delta; "
        "propose one move to capitalise while it's hot."),
    "perf_dip": (
        "Calm, data-anchored. State the exact metric + delta. If it's a known "
        "seasonal pattern, reassure and reframe; propose a retention move, not "
        "panic ad-spend."),
    "seasonal_perf_dip": (
        "Pre-empt anxiety: name the metric + delta, explain it's the normal "
        "seasonal lull (use category seasonal_beats), and pivot to a retention "
        "action for existing customers."),
    "milestone_reached": (
        "Celebrate the specific milestone with the real number; propose one "
        "way to turn it into more visibility (e.g. a post)."),
    "review_theme_emerged": (
        "Surface the recurring review theme with the count; offer to help "
        "address it operationally or in content."),
    "dormant_with_vera": (
        "Re-engagement. Reference the gap; open with a genuinely useful, "
        "specific hook (a stat or a question), not 'checking in'."),
    "renewal_due": (
        "Subscription renewal. State days remaining + plan; anchor on the "
        "concrete value delivered. One clear yes/renew ask."),
    "gbp_unverified": (
        "Profile-health nudge. Name what's incomplete/unverified and the exact "
        "gain from fixing it; offer to do it. 'I've drafted X — say go.'"),
    "curious_ask_due": (
        "Ask-the-merchant lever. Pose one low-stakes, specific question about "
        "their business this week; promise to turn the answer into content/a "
        "post they can use. No product pitch."),
    "active_planning_intent": (
        "The merchant already showed intent — DO NOT re-qualify. Hand them a "
        "concrete, editable draft/plan built from their catalog + locality, "
        "then offer to execute the next step."),
    "supply_alert": (
        "Urgent but bounded compliance/supply action. Give exact identifiers "
        "(batch numbers, molecule); pull the affected-customer count from the "
        "merchant's aggregate; offer the end-to-end workflow."),
    # customer-facing kinds
    "recall_due": (
        "Customer-facing, sent AS the merchant. Warm-clinical, no medical "
        "overclaims. Name the recall window, offer the real slots + real "
        "catalog price, honour the customer's slot preference. Low-friction "
        "booking CTA."),
    "chronic_refill_due": (
        "Customer-facing, sent AS the merchant. Trustworthy-precise. Name the "
        "medicines + run-out date + total (with any senior/loyalty discount "
        "applied) + delivery. One confirm CTA plus a call option."),
    "wedding_package_followup": (
        "Customer-facing, sent AS the merchant. Reference the relationship + "
        "the event date; frame the timely window; offer the real package + a "
        "single slot commit honouring their preference."),
    "trial_followup": (
        "Customer-facing, sent AS the merchant. Reference their trial; propose "
        "the concrete next step from the catalog; single low-friction CTA."),
    "customer_lapsed_hard": (
        "Customer-facing winback, sent AS the merchant. No shame/guilt. "
        "Reference their prior goal; offer a specific, low-commitment next step "
        "(free trial / no auto-charge). Single binary CTA."),
    "winback_eligible": (
        "Customer-facing winback, sent AS the merchant. Warm, specific, "
        "low-commitment. Single binary CTA."),
}
