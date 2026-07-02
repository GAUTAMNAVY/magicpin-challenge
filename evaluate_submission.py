#!/usr/bin/env python3
"""
Evaluate submission.jsonl using the judge's LLM scoring engine (Groq).

Reads each entry from submission.jsonl, matches it against the dataset for
context (trigger / merchant / category / customer), then calls the LLM scorer
and prints a detailed report.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SUBMISSION = ROOT / "submission.jsonl"
DATASET_DIR = ROOT / "dataset"

# ── LLM config — change PROVIDER + API_KEY to switch judge model ─────────────
# Options: "gemini" (free, works in India), "groq" (blocked in India),
#          "openai", "anthropic", "openrouter"
PROVIDER = "gemini"
API_KEY  = ""   # paste your API key here (Gemini: aistudio.google.com)
MODEL    = ""   # leave blank for provider default

# ── Reuse judge_simulator classes ────────────────────────────────────────────
sys.path.insert(0, str(ROOT))

# Patch the config vars so we can import judge_simulator without it exiting
import judge_simulator as js

js.LLM_PROVIDER = PROVIDER
js.LLM_API_KEY  = API_KEY
js.LLM_MODEL    = MODEL

# ── Helpers ──────────────────────────────────────────────────────────────────

def load_dataset():
    """Load categories, merchants, customers, triggers from seed files."""
    cats, merchants, customers, triggers = {}, {}, {}, {}

    cat_dir = DATASET_DIR / "categories"
    if cat_dir.exists():
        for f in cat_dir.glob("*.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            cats[d.get("slug", f.stem)] = d

    for fname, container, key, store in [
        ("merchants_seed.json", "merchants",  "merchant_id",  merchants),
        ("customers_seed.json", "customers",  "customer_id",  customers),
        ("triggers_seed.json",  "triggers",   "id",           triggers),
    ]:
        path = DATASET_DIR / fname
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            items = data.get(container, data.get(container.rstrip("s"), []))
            for item in items:
                if key in item:
                    store[item[key]] = item

    return cats, merchants, customers, triggers


def find_trigger_by_suppression_key(suppression_key: str, triggers: dict):
    for t in triggers.values():
        if t.get("suppression_key") == suppression_key:
            return t
    return None


def extract_merchant_id_from_suppression(suppression_key: str) -> str:
    """Best-effort: pull a merchant id like m_006 or m_006_southindian_... out of the key."""
    m = re.search(r'(m_\d+(?:_[a-z0-9]+)*)', suppression_key)
    return m.group(1) if m else ""


def find_merchant_by_partial_id(partial_id: str, merchants: dict):
    """Match m_006 against full keys like m_006_southindiancafe_restaurant_bangalore."""
    prefix = partial_id.rstrip("_")
    for mid, m in merchants.items():
        if mid == prefix or mid.startswith(prefix + "_"):
            return m
    return None


def load_submission():
    lines = []
    with open(SUBMISSION, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                lines.append(json.loads(line))
    return lines


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    js.print_header("Submission Evaluator — LLM Judge")
    js.print_info(f"Provider : {PROVIDER}  Model: {MODEL or '(default)'}")
    js.print_info(f"Input    : {SUBMISSION}")

    # Load dataset
    cats, merchants, customers, triggers = load_dataset()
    js.print_info(f"Dataset: {len(cats)} categories, {len(merchants)} merchants, "
                  f"{len(customers)} customers, {len(triggers)} triggers")

    # Load submission
    entries = load_submission()
    js.print_info(f"Submissions: {len(entries)} entries\n")

    # Build LLM scorer
    llm = js.create_provider()

    # Quick connectivity check
    js.print_info(f"Testing {PROVIDER} connection...")
    try:
        resp = llm.complete("Reply with one word: ready", "You are a test assistant.")
        js.print_success(f"{PROVIDER} connected — ping: {resp.strip()[:40]}")
    except Exception as e:
        js.print_fail(f"{PROVIDER} connection failed: {e}")
        sys.exit(1)

    dataset_obj = js.DatasetLoader(DATASET_DIR)
    dataset_obj.categories = cats
    dataset_obj.merchants  = merchants
    dataset_obj.customers  = customers
    dataset_obj.triggers   = triggers

    scorer = js.LLMScorer(llm, dataset_obj)
    all_scores = []

    for entry in entries:
        test_id = entry.get("test_id", "?")
        supp_key = entry.get("suppression_key", "")

        # Resolve trigger
        trigger = find_trigger_by_suppression_key(supp_key, triggers) or {}

        # Resolve merchant
        merchant = {}
        if trigger:
            merchant = merchants.get(trigger.get("merchant_id", ""), {})
        if not merchant:
            mid = extract_merchant_id_from_suppression(supp_key)
            merchant = find_merchant_by_partial_id(mid, merchants) if mid else {}

        # Resolve category
        category = cats.get(merchant.get("category_slug", ""), {}) if merchant else {}

        # Resolve customer
        customer = None
        if trigger and trigger.get("customer_id"):
            customer = customers.get(trigger["customer_id"])

        # Build a minimal action dict that the scorer expects
        action = {
            "body":            entry.get("body", ""),
            "cta":             entry.get("cta", "open_ended"),
            "send_as":         entry.get("send_as", "vera"),
            "suppression_key": supp_key,
            "trigger_id":      trigger.get("id", ""),
            "merchant_id":     merchant.get("merchant_id", ""),
        }

        js.print_section(f"{test_id} — {supp_key[:60]}")
        body_preview = entry.get("body", "")[:80]
        print(f"  Body: \"{body_preview}{'...' if len(entry.get('body',''))>80 else ''}\"\n")

        if not merchant:
            js.print_warn("No merchant context found — scoring with empty context")
        if not trigger:
            js.print_warn("Trigger not in seed dataset — using partial context")

        score = scorer.score(action, category, merchant, trigger, customer)
        all_scores.append((test_id, score))

        js.print_score_bar("Specificity",      score.specificity)
        js.print_reason(score.specificity_reason)
        js.print_score_bar("Category Fit",     score.category_fit)
        js.print_reason(score.category_fit_reason)
        js.print_score_bar("Merchant Fit",     score.merchant_fit)
        js.print_reason(score.merchant_fit_reason)
        js.print_score_bar("Decision Quality", score.decision_quality)
        js.print_reason(score.decision_quality_reason)
        js.print_score_bar("Engagement",       score.engagement_compulsion)
        js.print_reason(score.engagement_reason)

        if score.penalties:
            print(f"  Penalties: -{score.penalties}")
            for r in score.penalty_reasons:
                js.print_reason(r)

        print(f"\n  TOTAL: {score.total}/50")
        if score.hint:
            js.print_hint(score.hint)

    # ── Summary ──────────────────────────────────────────────────────────────
    js.print_section("FINAL SUMMARY")
    n = len(all_scores)
    if n == 0:
        js.print_warn("No scores produced.")
        return

    scores_only = [s for _, s in all_scores]

    # Per-test table
    print(f"  {'Test':6}  {'Spec':4} {'Cat':4} {'Mch':4} {'Dec':4} {'Eng':4}  {'Total':6}")
    print(f"  {'─'*6}  {'─'*4} {'─'*4} {'─'*4} {'─'*4} {'─'*4}  {'─'*6}")
    for tid, s in all_scores:
        colour = js.Colors.GREEN if s.total >= 40 else js.Colors.YELLOW if s.total >= 25 else js.Colors.RED
        print(f"  {tid:6}  {s.specificity:4} {s.category_fit:4} {s.merchant_fit:4} "
              f"{s.decision_quality:4} {s.engagement_compulsion:4}  "
              f"{colour}{s.total:6}{js.Colors.RESET}")

    avg_spec  = sum(s.specificity for s in scores_only) // n
    avg_cat   = sum(s.category_fit for s in scores_only) // n
    avg_mch   = sum(s.merchant_fit for s in scores_only) // n
    avg_dec   = sum(s.decision_quality for s in scores_only) // n
    avg_eng   = sum(s.engagement_compulsion for s in scores_only) // n
    avg_total = sum(s.total for s in scores_only) // n
    pct = (avg_total / 50) * 100

    print()
    js.print_score_bar("Avg Specificity",      avg_spec)
    js.print_score_bar("Avg Category Fit",      avg_cat)
    js.print_score_bar("Avg Merchant Fit",      avg_mch)
    js.print_score_bar("Avg Decision Quality",  avg_dec)
    js.print_score_bar("Avg Engagement",        avg_eng)

    colour = js.Colors.GREEN if pct >= 80 else js.Colors.YELLOW if pct >= 60 else js.Colors.RED
    print(f"\n  AVERAGE SCORE: {colour}{avg_total}/50 ({pct:.0f}%){js.Colors.RESET}")

    if pct >= 80:
        print(f"\n  {js.Colors.GREEN}EXCELLENT{js.Colors.RESET}")
    elif pct >= 60:
        print(f"\n  {js.Colors.YELLOW}GOOD{js.Colors.RESET}")
    elif pct >= 40:
        print(f"\n  {js.Colors.YELLOW}NEEDS IMPROVEMENT{js.Colors.RESET}")
    else:
        print(f"\n  {js.Colors.RED}BELOW EXPECTATIONS{js.Colors.RESET}")


if __name__ == "__main__":
    main()
