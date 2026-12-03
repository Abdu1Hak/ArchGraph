"""Read the numbered Gemini API keys (GEMINI_API_KEY, GEMINI_API_KEY_2, ...) from .env for parallel benchmark runs."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_keys() -> list[str]:
    text = (ROOT / ".env").read_text(encoding="utf-8-sig")
    keys = []
    for name in ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 10)]:
        m = re.search(rf"^{name}\s*=\s*(.+?)\s*$", text, flags=re.M)
        if m:
            keys.append(m.group(1).strip().strip("\"'"))
    return keys
