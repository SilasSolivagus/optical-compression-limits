"""基于原文生成问答对，并用裁判模型对压缩产物的作答评分。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from sepia.llm import LLMClient

_GEN_SYSTEM = (
    "你是评测集构建者。基于给定原文出题。"
    "fact 类问题必须能在原文中找到明确答案（具体数字、人名、时间、结论）。"
    "gist 类问题考察对整体主旨的理解。"
    '只输出 JSON 数组，每项形如 {"question":"","answer":"","kind":"fact"}，不要其他内容。'
)

_JUDGE_SYSTEM = (
    "你是评分员。给定一份可能有损的材料、一个问题和标准答案，"
    "判断依据该材料能否得出与标准答案一致的回答。"
    "只输出 1（一致）或 0（不一致），不要其他内容。"
)


@dataclass(frozen=True)
class QAItem:
    question: str
    answer: str
    kind: str


def parse_qa_response(raw: str) -> list[QAItem]:
    """容忍模型输出被 ```json 代码块包裹的情况。"""
    text = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    data = json.loads(text)
    return [
        QAItem(question=d["question"], answer=d["answer"], kind=d["kind"])
        for d in data
    ]


def build_qa(llm: LLMClient, passage: str, n_fact: int = 5, n_gist: int = 2) -> list[QAItem]:
    user = f"出 {n_fact} 道 fact 题和 {n_gist} 道 gist 题。\n\n原文：\n{passage}"
    return parse_qa_response(llm.complete(_GEN_SYSTEM, user, max_tokens=2048))


def score_answers(llm: LLMClient, compressed_text: str, items: list[QAItem]) -> float:
    if not items:
        return 0.0
    hits = 0
    for it in items:
        user = (
            f"材料：\n{compressed_text}\n\n"
            f"问题：{it.question}\n标准答案：{it.answer}"
        )
        verdict = llm.complete(_JUDGE_SYSTEM, user, max_tokens=4).strip()
        if verdict.startswith("1"):
            hits += 1
    return hits / len(items)
