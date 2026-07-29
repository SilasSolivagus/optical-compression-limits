"""截断基线。Bad Autoencoding 论文称光学方案表现与其相当，故为关键下界。"""
from __future__ import annotations

from sepia.compress.base import CompressionResult
from sepia.llm import ENCODER  # 复用统一的 token 计数口径，避免两处编码器不一致


class TruncateCompressor:
    def compress(self, text: str, budget_tokens: int) -> CompressionResult:
        ids = ENCODER.encode(text)
        kept = ids[:budget_tokens]
        out = ENCODER.decode(kept)
        return CompressionResult(
            text=out,
            token_cost=len(kept),
            method="truncate",
            meta={"original_tokens": len(ids)},
        )
