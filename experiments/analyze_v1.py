#!/usr/bin/env python3
"""V1 判读：问答准确率的方法对比与显著性。

**为什么要有这个脚本**：V1 的显著性此前是临时算出来写进文档的，
没有脚本，无法复算。本脚本固化口径。

**两种检验并列，因为它们对数据结构的假设不同**：

  二项近似 z   把每格 32 次判定当作独立的伯努利试验。
               这是乐观的——32 次判定聚在 8 个段落里，同一段落内的判定相关，
               有效样本量小于 32，故 z 偏大。
  配对 t       以段落为单位（n=8），对同一段落上两种方法的准确率求差。
               这是正确的单位，因为随机抽样的是段落而不是问题。

若二者结论一致，则该结论不依赖于对数据结构的假设。
若不一致，**以配对 t 为准**。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/v1_qa_compare.jsonl")
METHODS = ["optical", "summary", "truncate"]
N_FACT = 4          # 每段 4 道事实题，见 v1_qa_compare.py


def load() -> dict[tuple, dict[int, float]]:
    cells: dict[tuple, dict[int, float]] = defaultdict(dict)
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("method") not in METHODS or "accuracy_fact" not in r:
            continue
        cells[(r["budget"], r["method"])][r["passage_id"]] = r["accuracy_fact"]
    return cells


def binom_z(a: dict[int, float], b: dict[int, float]) -> float:
    p1, p2 = mean(a.values()), mean(b.values())
    n1, n2 = len(a) * N_FACT, len(b) * N_FACT
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return (p1 - p2) / se if se > 0 else float("nan")


def paired_t(a: dict[int, float], b: dict[int, float]) -> tuple[float, int]:
    pids = sorted(set(a) & set(b))
    d = [a[i] - b[i] for i in pids]
    if len(d) < 2 or stdev(d) == 0:
        return float("nan"), len(d)
    return mean(d) / (stdev(d) / math.sqrt(len(d))), len(d)


def main() -> None:
    cells = load()
    budgets = sorted({k[0] for k in cells})

    print("准确率（事实题）")
    print(f"{'预算':<8}" + "".join(f"{m:<12}" for m in METHODS))
    print("-" * 44)
    for b in budgets:
        row = "".join(f"{mean(cells[(b, m)].values()):<12.3f}" for m in METHODS)
        print(f"{b:<8}{row}")

    print()
    print("显著性：光学 vs 其余")
    print(f"{'预算':<8}{'对比':<12}{'二项 z':<12}{'配对 t':<12}{'n段':<6}")
    print("-" * 50)
    for b in budgets:
        opt = cells[(b, "optical")]
        for m in ("summary", "truncate"):
            z = binom_z(opt, cells[(b, m)])
            t, n = paired_t(opt, cells[(b, m)])
            print(f"{b:<8}{'vs ' + m:<12}{z:<+12.2f}{t:<+12.2f}{n:<6}")

    print()
    print("判读：|t| >= 2.36 为 n=8 时 p<0.05 的双尾临界值（df=7）。")
    print("      二项 z 把 32 次判定当独立试验，偏乐观；配对 t 以段落为单位，为准。")


if __name__ == "__main__":
    main()
