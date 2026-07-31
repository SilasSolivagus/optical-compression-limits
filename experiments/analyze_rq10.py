#!/usr/bin/env python3
"""RQ10 判读：字体之外的排版维度。

**主指标是 effective_chars，不是 CER。** 加大行距、加大边距都会使
画布装得更少因而认得更准；只看 CER 会把「装得少」误判为改进。
净效果只能看 effective_chars = chars_rendered × (1 - CER)。

判据（docs/研究方案.md，跑前写定）：
  某配置的 effective_chars 比基线高 >=5% 且配对 t>=2
      → 该维度有优化空间，「排版优化空间有限」不成立
  全部配置均不达标
      → 该说法在已测维度上成立
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/rq10_layout.jsonl")
BASE = "baseline"
EFF_MARGIN = 0.05
T_CRIT = 2.0


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    d = [x - y for x, y in zip(a, b)]
    if len(d) < 2 or stdev(d) == 0:
        return (mean(d) if d else 0.0), float("nan")
    return mean(d), mean(d) / (stdev(d) / math.sqrt(len(d)))


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    cells: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        cells[(r["font_size"], r["config"])][r["passage_id"]] = r

    sizes = sorted({r["font_size"] for r in rows})
    configs = sorted({r["config"] for r in rows}, key=lambda c: (c != BASE, c))
    npass = len({r["passage_id"] for r in rows})
    print(f"共 {len(rows)} 次推理，{len(configs)} 配置 × {len(sizes)} 字号 × {npass} 段")

    # 三个量一起看：装了多少、认对多少比例、净送达多少
    for metric, fmt, label in (
        ("chars_rendered", "{:<12.0f}", "装下的字数"),
        ("cer", "{:<12.4f}", "CER"),
        ("effective_chars", "{:<12.1f}", "effective_chars（主指标）"),
    ):
        print(f"\n{label}")
        print(f"{'配置':<16}" + "".join(f"S={s:<10}" for s in sizes))
        for c in configs:
            vals = []
            for s in sizes:
                cell = cells.get((s, c), {})
                vals.append(mean(x[metric] for x in cell.values())
                            if cell else float("nan"))
            print(f"{c:<16}" + "".join(fmt.format(v) for v in vals))

    # 重复幻觉率。CER 钳在 1.0，「认错一半」与「彻底崩溃」同分，须靠 length_ratio 分辨。
    print("\n重复幻觉率（length_ratio > 1.5）")
    print(f"{'配置':<16}" + "".join(f"S={s:<10}" for s in sizes))
    for c in configs:
        out = []
        for s in sizes:
            cell = cells.get((s, c), {})
            if not cell:
                out.append("—".ljust(12))
                continue
            h = sum(1 for x in cell.values() if (x["length_ratio"] or 0) > 1.5)
            out.append(f"{h}/{len(cell)} ({h / len(cell):.0%})".ljust(12))
        print(f"{c:<16}" + "".join(out))

    print(f"\n对基线的配对比较（主指标 effective_chars）")
    print(f"{'字号':<6}{'配置':<16}{'Δeff%':<12}{'t':<10}"
          f"{'ΔCER':<12}{'Δ装下字数':<12}{'判定':<10}")
    print("-" * 82)
    any_win = False
    for s in sizes:
        base_cell = cells.get((s, BASE), {})
        if not base_cell:
            continue
        for c in configs:
            if c == BASE:
                continue
            pids = sorted(set(base_cell) & set(cells.get((s, c), {})))
            if len(pids) < 2:
                continue
            de, te = paired([cells[(s, c)][p]["effective_chars"] for p in pids],
                            [base_cell[p]["effective_chars"] for p in pids])
            dc, _ = paired([cells[(s, c)][p]["cer"] for p in pids],
                           [base_cell[p]["cer"] for p in pids])
            dn, _ = paired([cells[(s, c)][p]["chars_rendered"] for p in pids],
                           [base_cell[p]["chars_rendered"] for p in pids])
            beff = mean(base_cell[p]["effective_chars"] for p in pids)
            rel = de / beff if beff else 0.0
            win = rel >= EFF_MARGIN and te >= T_CRIT
            any_win = any_win or win
            print(f"{s:<6}{c:<16}{rel * 100:<+12.2f}{te:<+10.2f}"
                  f"{dc:<+12.4f}{dn:<+12.0f}{'胜出' if win else '未胜出':<10}")

    print()
    if any_win:
        print("→ 存在胜出配置，「排版优化空间有限」在该维度上不成立，须修正。")
    else:
        print("→ 无任何配置达到预注册门槛。")
        print("  「排版优化空间有限」在行距、边距、分栏、prompt 四个维度上成立。")
        print("  仍未覆盖：字距（渲染器不支持，改动会破坏与此前实验的口径一致）。")


if __name__ == "__main__":
    main()
