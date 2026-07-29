"""LLM 摘要基线。这是产品中最可能被采用的朴素做法，也是本实验最关键的对手。"""
from __future__ import annotations

from sepia.compress.base import CompressionResult
from sepia.llm import LLMClient, count_tokens

_SYSTEM = (
    "你是一个信息压缩器。把用户给的文本压缩到指定长度以内，"
    "尽可能保留具体事实、数字、人名、时间和因果关系。"
    "只输出压缩后的内容，不要任何解释或前后缀。"
)


class SummaryCompressor:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def compress(self, text: str, budget_tokens: int) -> CompressionResult:
        user = f"请压缩到 {budget_tokens} 个 token 以内：\n\n{text}"
        out = self._llm.complete(_SYSTEM, user, max_tokens=budget_tokens)
        return CompressionResult(
            text=out,
            token_cost=count_tokens(out),
            method="summary",
            meta={"budget": budget_tokens},
        )
