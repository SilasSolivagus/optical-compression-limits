#!/usr/bin/env python3
"""审计裁判模型的输出质量。

V1 的全部数字依赖 score_answers 的判定，而该函数用 verdict.startswith("1")
判断对错——任何非 "1" 开头的返回（空串、解释、拒答、"1." 之外的格式）
一律静默算作答错，且不留任何痕迹。

这对所有被比较的方法是一致的，因此不构成差别偏袒；
但若裁判本身不稳定，全体分数会被同步压低，而我们无从察觉。
本脚本量化这一风险：重放 V1 的判定，统计畸形返回的比例。

不修改 sepia/eval/qa.py——该模块已通过审查，且实验已用它跑完，
中途修改会使已有结果与代码不一致。此处独立复算。
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

from sepia import SEED
from sepia.eval import build_qa, load_passages
from sepia.llm import LLMClient

# 与 sepia/eval/qa.py 中 _JUDGE_SYSTEM 保持一致，此处复制以便独立复算
JUDGE_SYSTEM = (
    "你是评分员。给定一份可能有损的材料、一个问题和标准答案，"
    "判断依据该材料能否得出与标准答案一致的回答。"
    "只输出 1（一致）或 0（不一致），不要其他内容。"
)

N_PASSAGES = 6
OUT = Path("results/judge_audit.jsonl")


def classify(raw: str) -> str:
    s = raw.strip()
    if s.startswith("1"):
        return "命中"
    if s.startswith("0"):
        return "未命中"
    if not s:
        return "畸形_空返回"
    return "畸形_其他"


def main() -> None:
    rng = random.Random(SEED)
    llm = LLMClient()
    passages = [" ".join(p.split()) for p in load_passages("data/corpus.txt")[:N_PASSAGES]]

    tally: Counter[str] = Counter()
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            items = build_qa(llm, passage, n_fact=4, n_gist=2)
            for it in items:
                # 三种材料：完整原文、截断一半、空材料。
                # 空材料是关键探针——裁判此时应当稳定输出 0，
                # 若它在此返回畸形内容，说明它在信息不足时行为不可靠。
                for cond, material in (
                    ("完整", passage),
                    ("截半", passage[: len(passage) // 2]),
                    ("空", ""),
                ):
                    user = (f"材料：\n{material}\n\n"
                            f"问题：{it.question}\n标准答案：{it.answer}")
                    raw = llm.complete(JUDGE_SYSTEM, user, max_tokens=4)
                    kind = classify(raw)
                    tally[(cond, kind)] += 1
                    f.write(json.dumps({
                        "passage_id": pid, "condition": cond, "kind": kind,
                        "raw": raw[:40], "question": it.question[:50],
                    }, ensure_ascii=False) + "\n")
                    f.flush()

    total = sum(tally.values())
    malformed = sum(v for (_, k), v in tally.items() if k.startswith("畸形"))
    print(f"\n共 {total} 次判定")
    print(f"畸形返回 {malformed} 次，占 {malformed / total:.2%}")
    print()
    print(f"{'材料':<8}{'命中':<8}{'未命中':<8}{'畸形空':<8}{'畸形其他':<8}")
    for cond in ("完整", "截半", "空"):
        row = [tally.get((cond, k), 0) for k in
               ("命中", "未命中", "畸形_空返回", "畸形_其他")]
        print(f"{cond:<8}" + "".join(f"{v:<8}" for v in row))
    print()
    print("判读：畸形率 <2% 则 V1 的数字可信；")
    print("      >5% 则全体分数被系统性压低，V1 结论需加注。")
    print("      「空材料」一列若出现命中，说明裁判在无信息时也会判对，")
    print("      那是更严重的问题——它会抬高所有方法的分数。")


if __name__ == "__main__":
    main()
