"""OpenAI 兼容的 LLM 客户端封装与 token 计数。"""
from __future__ import annotations

import os
from dataclasses import dataclass

import tiktoken
from openai import OpenAI

# 公开导出：全项目唯一的编码器实例，truncate 等模块复用它以保证口径一致
ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """统一的 token 计数口径。所有方案的 token 预算都以此为准。"""
    return len(ENCODER.encode(text))


@dataclass
class LLMClient:
    """从环境变量读取配置的 OpenAI 兼容客户端。"""

    base_url: str = ""
    model: str = ""
    api_key: str = ""

    def __post_init__(self) -> None:
        self.base_url = self.base_url or os.environ["SEPIA_LLM_BASE_URL"]
        self.model = self.model or os.environ["SEPIA_LLM_MODEL"]
        self.api_key = self.api_key or os.environ["SEPIA_LLM_API_KEY"]
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return resp.choices[0].message.content or ""
