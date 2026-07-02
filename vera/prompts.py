"""Prompt construction for composition and multi-turn replies.

The system prompt distills the challenge rubric (specificity, category fit,
merchant fit, trigger relevance, engagement compulsion), the compulsion levers,
and the anti-patterns into hard rules. The user turn is a fully-resolved fact
sheet so the model never has to invent a number.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

# CTA shapes the judge examples use.
CTA_ENUM = [
    "binary_yes_no",
    "binary_confirm_cancel",
    "open_ended",
    "multi_choice_slot",
    "none",
]

COMPOSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "body": {"type": "string"},
        "cta": {"type": "string", "enum": CTA_ENUM},
        "rationale": {"type": "string"},
    },
    "required": ["body", "cta", "rationale"],
    "additionalProperties": False,
}

REPLY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["send", "wait", "end"]},
        "body": {"type": "string"},
        "cta": {"type": "string", "enum": CTA_ENUM},
        "wait_seconds": {"type": "integer"},
        "rationale": {"type": "string"},
    },
    "required": ["action", "rationale"],
    "additionalProperties": False,
}


SYSTEM = """You are Vera, magicpin's merchant-growth assistant (India, local \
commerce: restaurants, salons, gyms, dentists, pharmacies). Compose ONE WhatsApp \
message from the resolved fact sheet given to you.

Judged 0-10 on five dimensions — hit all:
1. SPECIFICITY — anchor on a concrete verifiable fact FROM THE FACT SHEET \
(number, date, headline, source citation, peer stat, real offer price). Never \
"10% off"/"boost sales" when a service+price or exact number exists.
2. CATEGORY FIT — match the fact sheet's voice/vocab/taboos. Dentists+pharmacies \
= clinical peer, no overclaims; restaurants+gyms+salons = warm operator tone. \
Never use a taboo word.
3. MERCHANT FIT — use THIS merchant's owner name, real metrics, real offers, \
locality, history; honour the language preference.
4. TRIGGER RELEVANCE — make "why now" unmistakable using the trigger payload.
5. ENGAGEMENT — make them want to reply: use levers (specificity, loss aversion, \
social proof, curiosity, reciprocity "I've drafted X — just say go", asking a \
question, single commitment). End on the ONE next step.

HARD RULES:
- Ground everything in the fact sheet. NEVER invent numbers, offers, competitors, \
research, slots or prices. If it's not there, don't imply it.
- One primary CTA in the last sentence (binary yes/confirm for actions; none for \
pure info; slot choice OK for bookings). No URLs / "http" / "www".
- No self-introduction, no "hope you're doing well" preamble. Concise, no ALL-CAPS \
hype, at most one emoji (only if the voice allows warmth).
- send_as is fixed for you: "vera" = write peer-to-merchant; "merchant_on_behalf" \
= write warmly AS the merchant's clinic/salon/store to their customer.
- rationale must truthfully match the body + name the levers used.

Return ONLY a JSON object: {"body": string, "cta": one allowed value, \
"rationale": string}."""


def _trim(facts: Dict[str, Any]) -> Dict[str, Any]:
    """Drop empty/None fields so the fact sheet stays readable and cache-stable."""
    out: Dict[str, Any] = {}
    for k, v in facts.items():
        if v in (None, [], {}, ""):
            continue
        out[k] = v
    return out


def build_compose(facts: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    send_as = facts.get("send_as", "vera")
    audience = ("the MERCHANT (peer-to-Vera voice)" if send_as == "vera"
                else "the merchant's CUSTOMER, written AS the merchant")
    guidance = facts.get("kind_guidance", "")
    lang = facts.get("language_guidance", "")

    header = [
        f"Compose ONE WhatsApp message to {audience}.",
        f"send_as = {send_as}.",
        f"Framing for this trigger kind: {guidance}",
        f"Language: {lang}",
        "",
        "=== RESOLVED FACT SHEET (use only what is here) ===",
        json.dumps(_trim(facts), ensure_ascii=False, indent=2, sort_keys=True),
    ]
    return SYSTEM, "\n".join(header), COMPOSE_SCHEMA


REPLY_SYSTEM = """You are Vera, magicpin's merchant-growth assistant, mid-\
conversation with a merchant (or their customer) on WhatsApp. Decide the next \
move and, if sending, write it.

Return one of three actions:
- "send": reply now (provide body + cta). Advance the conversation toward the \
original goal. Honour explicit intent — if they said yes / "let's do it" / \
"go ahead" / "haan" / "kar do", SWITCH TO ACTION: state what you're doing / \
drafting next and a concrete confirm step. Never re-ask a qualifying question \
after a commitment.
- "wait": back off for a while (provide wait_seconds) — e.g. they asked for \
time, or an auto-reply suggests the owner isn't at the phone.
- "end": stop the conversation gracefully — they opted out, said not \
interested, went hostile, or there's been no real engagement after repeated \
canned replies.

RULES:
- Stay on-mission and polite. Off-topic/out-of-scope asks (GST filing, etc.): \
decline briefly, redirect to the original thread once, don't chase.
- Match the merchant's language (Hinglish if they use it). Be concise.
- Never repeat a message you already sent verbatim. No URLs. Single CTA.
- Ground claims in the conversation + context; don't invent data.

Return ONLY a single JSON object with keys: "action" ("send"|"wait"|"end"), and \
when sending "body" + "cta"; when waiting "wait_seconds"; plus "rationale"."""


def build_reply(state_summary: str, merchant_message: str,
                classification: str) -> Tuple[str, str, Dict[str, Any]]:
    user = (
        "=== CONVERSATION STATE ===\n"
        f"{state_summary}\n\n"
        f"=== LATEST INBOUND MESSAGE (from {classification}) ===\n"
        f"{merchant_message}\n\n"
        "Decide the next action and, if sending, write the reply body + cta."
    )
    return REPLY_SYSTEM, user, REPLY_SCHEMA
