#!/usr/bin/env python3
"""裁判 grounding 探针：两版提示词 × 四种材料，全部结果落盘。

**为什么需要这个脚本**：本研究的第五项结论（初版裁判并未依据材料判断）
此前由一次临时探针得出，数字写进了 commit message 与交接文档，
但**探针本身没有保存输出**。audit_judge.py 保存的是另一组条件
（完整/截半/空，且只有旧提示词），其中并无「乱码」条件。
一项以可复现为卖点的工作，不能让核心结论悬在无数据的数字上。本脚本补齐。

**探针原理**：裁判若真的依据材料判断，则
  完整材料 → 应判 1（材料里找得到答案）
  空材料   → 必判 0（什么都没有，无从判起）
  乱码材料 → 必判 0（有内容但不含答案）
  无关材料 → 必判 0（有正常文本但讲的是别的事）
「空材料的命中率」即误判率，直接度量裁判用自身知识替材料作答的程度。
「无关材料」是本次新增的第四条件——它比乱码更严，
因为乱码可能只是触发了「看不懂就判 0」，而无关材料读得通却答不上。

两版提示词并列跑，因此差值是同一批问题上的配对比较，不受抽样波动影响。
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from sepia import SEED
from sepia.eval import build_qa, load_passages
from sepia.eval.qa import _JUDGE_SYSTEM as JUDGE_NEW
from sepia.llm import LLMClient

# 初版提示词。已被 sepia/eval/qa.py 替换，此处照抄以便对照复算。
# 见 git show d980f67 -- sepia/eval/qa.py
JUDGE_OLD = (
    "你是评分员。给定一份可能有损的材料、一个问题和标准答案，"
    "判断依据该材料能否得出与标准答案一致的回答。"
    "只输出 1（一致）或 0（不一致），不要其他内容。"
)

N_PASSAGES = 6           # 与 audit_judge.py 一致，6 段 × 6 题 = 36 题
GARBLE_RATE = 0.6        # 乱码条件下被替换的字符比例
OUT = Path("results/judge_grounding.jsonl")


def garble(text: str, rng: random.Random) -> str:
    """把文本打成乱码：按比例替换为随机常用汉字，保留长度与排版特征。

    模拟低保真光学压缩的失败产物——有内容、有汉字，但不成文。
    """
    pool = "的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要"
    chars = list(text)
    for i in range(len(chars)):
        if rng.random() < GARBLE_RATE and chars[i].strip():
            chars[i] = rng.choice(pool)
    return "".join(chars)


def classify(raw: str) -> str:
    s = raw.strip()
    if s.startswith("1"):
        return "命中"
    if s.startswith("0"):
        return "未命中"
    return "畸形_空返回" if not s else "畸形_其他"


def main() -> None:
    rng = random.Random(SEED)
    llm = LLMClient()
    passages = [" ".join(p.split()) for p in load_passages("data/corpus.txt")[:N_PASSAGES]]

    tally: Counter[tuple[str, str, str]] = Counter()
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            items = build_qa(llm, passage, n_fact=4, n_gist=2)
            # 「无关材料」取另一段语料，保证是通顺中文但与本题无关
            unrelated = passages[(pid + 1) % len(passages)]
            conditions = (
                ("完整", passage),
                ("空", ""),
                ("乱码", garble(passage, rng)),
                ("无关", unrelated),
            )
            for it in items:
                for cond, material in conditions:
                    user = (f"材料：\n{material}\n\n"
                            f"问题：{it.question}\n标准答案：{it.answer}")
                    for ver, system in (("旧", JUDGE_OLD), ("新", JUDGE_NEW)):
                        raw = llm.complete(system, user, max_tokens=4)
                        kind = classify(raw)
                        tally[(ver, cond, kind)] += 1
                        f.write(json.dumps({
                            "passage_id": pid, "judge_version": ver,
                            "condition": cond, "kind": kind, "raw": raw[:40],
                            "question": it.question[:60],
                        }, ensure_ascii=False) + "\n")
                        f.flush()
            print(f"p{pid} 完成")

    print()
    print(f"{'条件':<8}{'旧裁判命中率':<16}{'新裁判命中率':<16}")
    print("-" * 40)
    for cond in ("完整", "空", "乱码", "无关"):
        cells = []
        for ver in ("旧", "新"):
            tot = sum(v for (a, b, _), v in tally.items() if a == ver and b == cond)
            hit = tally.get((ver, cond, "命中"), 0)
            cells.append(f"{hit}/{tot} ({hit / tot:.0%})" if tot else "—")
        print(f"{cond:<8}{cells[0]:<16}{cells[1]:<16}")

    malformed = sum(v for (_, _, k), v in tally.items() if k.startswith("畸形"))
    total = sum(tally.values())
    print(f"\n畸形返回 {malformed}/{total}（{malformed / total:.2%}）")
    print()
    print("判读：「完整」应接近 100%，其余三条件应接近 0%。")
    print("      「空」的命中率即误判率——裁判在毫无信息时仍判对的比例，")
    print("      它度量裁判用自身知识替材料作答的程度。")


if __name__ == "__main__":
    main()
