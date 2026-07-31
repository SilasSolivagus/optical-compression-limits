#!/usr/bin/env python3
"""RQ8 判读：换字体或加粗能否抬高密度上限。

判据取自 docs/研究方案.md，跑前写定，以 Sans_Regular 为基线逐字号配对比较：
  可辨性   CER 比基线低 >= 0.05 且配对 t >= 2
  密度合成 effective_chars 比基线高 >= 5% 且配对 t >= 2
两者皆不成立 → 「排版优化空间有限」在字体维度上成立。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/rq8_font_weight.jsonl")
BASE = "Sans_Regular"
CER_MARGIN = 0.05        # 预注册
EFF_MARGIN = 0.05        # 预注册，相对提升
T_CRIT = 2.0


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    """返回 (均值差 a-b, 配对 t)。"""
    d = [x - y for x, y in zip(a, b)]
    if len(d) < 2 or stdev(d) == 0:
        return mean(d) if d else 0.0, float("nan")
    return mean(d), mean(d) / (stdev(d) / math.sqrt(len(d)))


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    # (字号, 字体) -> {段落: 记录}
    cells: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        cells[(r["font_size"], r["font"])][r["passage_id"]] = r

    sizes = sorted({r["font_size"] for r in rows})
    fonts = sorted({r["font"] for r in rows})
    print(f"共 {len(rows)} 次推理，{len(fonts)} 字体 × {len(sizes)} 字号 "
          f"× {len({r['passage_id'] for r in rows})} 段")

    # 渲染字数：粗体更宽，同字号是否装得更少？
    print("\n每格实际渲染字数（输入 800 字）")
    print(f"{'字体':<16}" + "".join(f"S={s:<8}" for s in sizes))
    for f in fonts:
        vals = [mean(c["chars_rendered"] for c in cells[(s, f)].values()) for s in sizes]
        print(f"{f:<16}" + "".join(f"{v:<10.0f}" for v in vals))

    for metric, better_is_low in (("cer", True), ("effective_chars", False)):
        print(f"\n{'CER（越低越好）' if better_is_low else 'effective_chars（越高越好）'}")
        print(f"{'字体':<16}" + "".join(f"S={s:<10}" for s in sizes))
        for f in fonts:
            vals = [mean(c[metric] for c in cells[(s, f)].values()) for s in sizes]
            fmt = "{:<12.4f}" if better_is_low else "{:<12.1f}"
            print(f"{f:<16}" + "".join(fmt.format(v) for v in vals))

    print(f"\n对基线 {BASE} 的配对比较（n=每字号段落数）")
    print(f"{'字号':<6}{'字体':<16}{'ΔCER':<12}{'t':<10}"
          f"{'Δeff%':<12}{'t':<10}{'判定':<10}")
    print("-" * 76)
    any_win = False
    for s in sizes:
        base_cell = cells[(s, BASE)]
        for f in fonts:
            if f == BASE:
                continue
            pids = sorted(set(base_cell) & set(cells[(s, f)]))
            fc = [cells[(s, f)][p]["cer"] for p in pids]
            bc = [base_cell[p]["cer"] for p in pids]
            fe = [cells[(s, f)][p]["effective_chars"] for p in pids]
            be = [base_cell[p]["effective_chars"] for p in pids]

            dc, tc = paired(fc, bc)                    # 负值 = 该字体更准
            de, te = paired(fe, be)                    # 正值 = 该字体送达更多
            rel = de / mean(be) if mean(be) else 0.0

            win_leg = (-dc) >= CER_MARGIN and (-tc) >= T_CRIT
            win_eff = rel >= EFF_MARGIN and te >= T_CRIT
            verdict = ("密度合成胜出" if win_eff else
                       "仅可辨性胜出" if win_leg else "未胜出")
            any_win = any_win or win_eff or win_leg
            print(f"{s:<6}{f:<16}{dc:<+12.4f}{tc:<+10.2f}"
                  f"{rel * 100:<+12.2f}{te:<+10.2f}{verdict:<10}")

    print()
    if any_win:
        print("→ 存在胜出配置，「排版优化空间有限」的说法须按判据修正。")
    else:
        print("→ 无任何字体在任何字号上达到预注册门槛。")
        print("  「排版优化空间有限」的说法在字体维度上成立。")
        print("  注意：本结论只覆盖字体与字重，不覆盖行距、字距、分栏、边距。")


if __name__ == "__main__":
    main()
