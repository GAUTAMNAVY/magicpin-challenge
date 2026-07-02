"""Vera — magicpin merchant-AI assistant.

A stateful WhatsApp engagement bot built on the 4-context composition
framework (category, merchant, trigger, customer). See README.md.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["__version__"]

__version__ = "1.0.0"


def _load_dotenv() -> None:
    """Populate os.environ from a project-root .env file, if present.

    Runs at package import so ``vera.config`` (imported next) sees the values.
    Zero-dependency: a plain KEY=VALUE parser. Real environment variables
    always win over .env, so container/platform config is never overridden.
    """
    path = Path(__file__).resolve().parent.parent / ".env"
    if not path.is_file():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


_load_dotenv()
