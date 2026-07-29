"""语料加载。段落以 --- 分隔，按字数过滤。"""
from __future__ import annotations

from pathlib import Path

SEPARATOR = "\n---\n"


def load_passages(path: str, min_chars: int = 1500, max_chars: int = 3000) -> list[str]:
    raw = Path(path).read_text(encoding="utf-8")
    parts = [p.strip() for p in raw.split(SEPARATOR)]
    return [p for p in parts if min_chars <= len(p) <= max_chars]
