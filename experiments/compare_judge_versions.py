#!/usr/bin/env python3
"""对照两版裁判提示词对 V1 结论的影响。

审计发现初版裁判对「空材料」判命中率 100%——它并未依据材料判断。
该缺陷被修正后 V1 需重跑。本脚本把两轮结果并列，
用以回答一个方法论问题：**裁判的 grounding 程度如何改变结论？**

这一对照本身有独立价值：大量使用 LLM 作裁判的评测工作
并不检查裁判是否真的依据材料判断。本文提供一个量化的反例。

用法：两轮数据齐备后运行。
  results/v1_round1_oldjudge.jsonl   旧裁判
  results/v1_qa_compare.jsonl        新裁判
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

OLD = Path("results/v1_round1_oldjudge.jsonl")
NEW = Path("results/v1_qa_compare.jsonl")


def load(path: Path) -> dict[tuple, list[float]]:
    if not path.exists():
        return {}
    cells: dict[tuple, list[float]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "error" in r:
            continue
        cells[(r["method"], r["budget"])].append(r["accuracy_fact"])
    return cells


def main() -> None:
    old, new = load(OLD), load(NEW)
    if not new:
        print(f"新一轮数据尚未生成：{NEW}")
        return

    keys = sorted(set(old) | set(new), key=lambda k: (str(k[1]), k[0]))
    print(f"{'方法':<10}{'预算':<8}{'旧裁判':<10}{'新裁判':<10}{'变化':<10}")
    print("-" * 48)
    for k in keys:
        m, b = k
        o = mean(old[k]) if k in old else None
        n = mean(new[k]) if k in new else None
        os_ = f"{o:.3f}" if o is not None else "—"
        ns_ = f"{n:.3f}" if n is not None else "—"
        ch = f"{n - o:+.3f}" if (o is not None and n is not None) else "—"
        print(f"{m:<10}{str(b):<8}{os_:<10}{ns_:<10}{ch:<10}")

    print()
    print("要看的两件事：")
    print("  1. 绝对值是否整体下降——旧裁判对空材料判 100% 命中，故普遍虚高")
    print("  2. 方法之间的排序是否改变——若排序不变，则原结论在更严格的裁判下依然成立")

    # 排序是否改变
    for b in sorted({k[1] for k in keys if k[1] is not None}, key=str):
        rank = lambda src: [m for m, _ in sorted(
            [(k[0], mean(src[k])) for k in src if k[1] == b],
            key=lambda x: -x[1])]
        ro, rn = (rank(old) if old else []), rank(new)
        if ro and rn:
            same = "一致" if ro == rn else "改变"
            print(f"  @{b}: 旧 {' > '.join(ro)}   新 {' > '.join(rn)}   排序{same}")


if __name__ == "__main__":
    main()
