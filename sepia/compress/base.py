"""压缩方案的统一契约。所有方案的产物必须是文本，以保证评测可比。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class CompressionResult:
    text: str          # 解压/还原后的文本，送入裁判模型
    token_cost: int    # 该方案实际占用的 token 数（光学方案为视觉 token 数）
    method: str
    meta: dict = field(default_factory=dict)


class Compressor(Protocol):
    def compress(self, text: str, budget_tokens: int) -> CompressionResult: ...
