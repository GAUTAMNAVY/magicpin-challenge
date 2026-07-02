"""Provider health tracking for the /v1/status endpoint.

Design goal: the status endpoint must answer in well under 200 ms even when an
upstream LLM API is completely down. We therefore NEVER probe an upstream from
the request path. Instead:

  * Every real composition call records its outcome + latency here (passive,
    zero extra quota).
  * An optional slow background prober can actively check liveness when there's
    no traffic (off by default to conserve free-tier quota).

The endpoint just reads the cached snapshot -> microseconds.

State model per provider:
  up        — last call succeeded
  degraded  — throttled (rate-limited) or 1-2 consecutive errors; API reachable
  down      — >= 3 consecutive hard errors (unreachable / failing)
  unknown   — no data yet
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

_WINDOW = 500          # rolling outcomes kept per provider for uptime %
_DOWN_AFTER = 3        # consecutive hard errors -> "down"

Outcome = str          # "ok" | "rate_limited" | "error"


class ProviderHealth:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._p: Dict[str, Dict[str, Any]] = {}
        self._started = time.time()

    def _slot(self, provider: str) -> Dict[str, Any]:
        s = self._p.get(provider)
        if s is None:
            s = {
                "state": "unknown", "last_latency_ms": None,
                "last_ok_at": None, "last_checked_at": None,
                "consecutive_failures": 0,
                "calls": 0, "ok": 0, "rate_limited": 0, "errors": 0,
                "recent": deque(maxlen=_WINDOW),  # (ts, reachable_bool)
            }
            self._p[provider] = s
        return s

    def seed(self, providers: List[str]) -> None:
        """Pre-create slots so the endpoint lists providers before any traffic."""
        with self._lock:
            for p in providers:
                self._slot(p)

    def record(self, provider: str, outcome: Outcome,
               latency_ms: Optional[float] = None) -> None:
        now = time.time()
        with self._lock:
            s = self._slot(provider)
            s["calls"] += 1
            s["last_checked_at"] = now
            if latency_ms is not None:
                s["last_latency_ms"] = round(latency_ms)
            if outcome == "ok":
                s["ok"] += 1
                s["consecutive_failures"] = 0
                s["state"] = "up"
                s["last_ok_at"] = now
                s["recent"].append((now, True))
            elif outcome == "rate_limited":
                s["rate_limited"] += 1
                s["consecutive_failures"] = 0
                s["state"] = "degraded"           # API is up, just throttled
                s["recent"].append((now, True))
            else:  # error / timeout / network
                s["errors"] += 1
                s["consecutive_failures"] += 1
                s["state"] = ("down" if s["consecutive_failures"] >= _DOWN_AFTER
                              else "degraded")
                s["recent"].append((now, False))

    def snapshot(self, providers: Optional[List[str]] = None) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            if providers:
                for p in providers:
                    self._slot(p)
            out: Dict[str, Any] = {}
            for prov, s in self._p.items():
                recent: List[Tuple[float, bool]] = list(s["recent"])
                total = len(recent)
                reachable = sum(1 for _ts, r in recent if r)
                out[prov] = {
                    "state": s["state"],
                    "last_latency_ms": s["last_latency_ms"],
                    "consecutive_failures": s["consecutive_failures"],
                    "calls": s["calls"], "ok": s["ok"],
                    "rate_limited": s["rate_limited"], "errors": s["errors"],
                    "uptime_pct": (round(100.0 * reachable / total, 1)
                                   if total else None),
                    "success_pct": (round(100.0 * s["ok"] / total, 1)
                                    if total else None),
                    "last_ok_seconds_ago": (round(now - s["last_ok_at"], 1)
                                            if s["last_ok_at"] else None),
                    "last_checked_seconds_ago": (round(now - s["last_checked_at"], 1)
                                                 if s["last_checked_at"] else None),
                }
            return out


# process-wide singleton
HEALTH = ProviderHealth()
