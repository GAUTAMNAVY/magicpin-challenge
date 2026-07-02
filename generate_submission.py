#!/usr/bin/env python3
"""Produce submission.jsonl for the 30 canonical (merchant, trigger) test pairs.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...      # for high-quality output
    python generate_submission.py            # writes submission.jsonl

If the expanded dataset (with test_pairs.json) isn't present, this first runs
dataset/generate_dataset.py to build it. Without an API key it still runs, using
the deterministic template composer (lower quality — set the key for the real
submission).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).parent
DATASET = ROOT / "dataset"
EXPANDED = DATASET / "expanded"

sys.path.insert(0, str(ROOT))
from vera.composer import compose_full  # noqa: E402
from vera import llm  # noqa: E402


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def ensure_expanded() -> None:
    if (EXPANDED / "test_pairs.json").exists():
        return
    print("[info] expanding dataset via generate_dataset.py ...")
    subprocess.run(
        [sys.executable, str(DATASET / "generate_dataset.py"), "--out", str(EXPANDED)],
        check=True, cwd=str(DATASET),
    )


def _index(dir_or_file: Path, key: str) -> Dict[str, Any]:
    """Index either a directory of per-item json files or a *_seed.json list."""
    out: Dict[str, Any] = {}
    if dir_or_file.is_dir():
        for f in sorted(dir_or_file.glob("*.json")):
            item = _load_json(f)
            if key in item:
                out[item[key]] = item
            elif "slug" in item:
                out[item["slug"]] = item
    return out


def load_contexts() -> Dict[str, Dict[str, Any]]:
    cats: Dict[str, Any] = {}
    for f in sorted((EXPANDED / "categories").glob("*.json")):
        c = _load_json(f)
        cats[c.get("slug", f.stem)] = c
    return {
        "categories": cats,
        "merchants": _index(EXPANDED / "merchants", "merchant_id"),
        "customers": _index(EXPANDED / "customers", "customer_id"),
        "triggers": _index(EXPANDED / "triggers", "id"),
    }


def load_test_pairs() -> List[Dict[str, Any]]:
    tp = EXPANDED / "test_pairs.json"
    data = _load_json(tp)
    if isinstance(data, dict):
        data = data.get("test_pairs") or data.get("pairs") or []
    return data


def main() -> int:
    ensure_expanded()
    ctx = load_contexts()
    pairs = load_test_pairs()
    if not pairs:
        print("[error] no test pairs found", file=sys.stderr)
        return 1

    print(f"[info] {llm.status()}; composing {len(pairs)} messages ...")
    # Pace calls to stay under free-tier RPM limits (Gemini free ~= 10 rpm).
    # Set VERA_PACE_SECONDS=0 to disable when using a paid/high-limit key.
    pace = float(os.environ.get("VERA_PACE_SECONDS", "6.5")) if llm.available() else 0.0

    out_path = ROOT / "submission.jsonl"
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, pair in enumerate(pairs, 1):
            if pace and i > 1:
                time.sleep(pace)
            test_id = pair.get("test_id") or f"T{i:02d}"
            trg = ctx["triggers"].get(pair.get("trigger_id"))
            merchant = ctx["merchants"].get(pair.get("merchant_id"))
            if not (trg and merchant):
                print(f"[warn] {test_id}: missing merchant/trigger, skipping")
                continue
            category = ctx["categories"].get(merchant.get("category_slug"))
            cust_id = pair.get("customer_id") or trg.get("customer_id")
            customer = ctx["customers"].get(cust_id) if cust_id else None

            # Retry rate-limited fallbacks so the submission is all-LLM.
            composed = compose_full(category, merchant, trg, customer)
            attempts = 0
            while (composed.get("_source") == "fallback" and llm.available()
                   and attempts < 3):
                attempts += 1
                time.sleep(max(pace, 6.0))
                composed = compose_full(category, merchant, trg, customer)

            src = composed.get("_source", "fallback")
            line = {
                "test_id": test_id,
                "body": composed["body"],
                "cta": composed["cta"],
                "send_as": composed["send_as"],
                "suppression_key": composed["suppression_key"],
                "rationale": composed["rationale"],
            }
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            print(f"  [{test_id}] ({src}) {composed['body'][:64]}...")

    print(f"[done] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
