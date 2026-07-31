#!/usr/bin/env python3
"""RQ9 判读：字重连续轴与字形风格轴。

**核心检验是 H9a**，它能推翻 RQ8 给出的机制解释：
RQ8 观察到加粗更差，解释为「加粗填死字内空隙，损失有效分辨率」。
若该解释成立，则小字号下 CER 应随字重**单调上升**，
且比 Regular 更细的 Thin/Light 应当**优于** Regular。
**若 Thin/Light 并不优于 Regular，该解释被推翻，须另寻原因。**

判据与 RQ8 一致：以 Sans Regular 为基线逐字号配对比较，
CER 低 >=0.05 且 t>=2，或 effective_chars 高 >=5% 且 t>=2，方为胜出。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/rq9_font_family.jsonl")
BASE = "Sans_Regular"
CER_MARGIN = 0.05
EFF_MARGIN = 0.05
T_CRIT = 2.0
# 由细到粗，用于检验单调性
WEIGHT_ORDER = ["Sans_Thin", "Sans_Light", "Sans_Regular",
                "Sans_Medium", "Sans_Bold", "Sans_Black"]


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    d = [x - y for x, y in zip(a, b)]
    if len(d) < 2 or stdev(d) == 0:
        return (mean(d) if d else 0.0), float("nan")
    return mean(d), mean(d) / (stdev(d) / math.sqrt(len(d)))


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    cells: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        cells[(r["font_size"], r["font"])][r["passage_id"]] = r

    sizes = sorted({r["font_size"] for r in rows})
    fonts = sorted({r["font"] for r in rows})
    npass = len({r["passage_id"] for r in rows})
    print(f"共 {len(rows)} 次推理，{len(fonts)} 字体 × {len(sizes)} 字号 × {npass} 段")

    cov = {r["font"]: r["coverage"] for r in rows}
    low = [f for f, c in cov.items() if c < 0.99]
    if low:
        print(f"⚠ 覆盖率不足，不参与比较：{low}")

    for metric, low_better in (("cer", True), ("effective_chars", False)):
        label = "CER（越低越好）" if low_better else "effective_chars（越高越好）"
        print(f"\n{label}")
        print(f"{'字体':<16}" + "".join(f"S={s:<10}" for s in sizes))
        for f in fonts:
            vals = []
            for s in sizes:
                c = cells.get((s, f), {})
                vals.append(mean(x[metric] for x in c.values()) if c else float("nan"))
            fmt = "{:<12.4f}" if low_better else "{:<12.1f}"
            print(f"{f:<16}" + "".join(fmt.format(v) for v in vals))

    # 重复幻觉率。CER 钳在 1.0，「认错一半」与「彻底崩溃陷入重复」同分，
    # 必须靠 length_ratio 分辨。判据 >1.5 与 analyze_exp0.py 保持一致。
    print("\n重复幻觉率（length_ratio > 1.5，CER 无法与「认错字」区分）")
    print(f"{'字体':<16}" + "".join(f"S={s:<10}" for s in sizes))
    for f in fonts:
        out = []
        for s in sizes:
            cell = cells.get((s, f), {})
            if not cell:
                out.append("—".ljust(12))
                continue
            h = sum(1 for x in cell.values() if (x["length_ratio"] or 0) > 1.5)
            out.append(f"{h}/{len(cell)} ({h / len(cell):.0%})".ljust(12))
        print(f"{f:<16}" + "".join(out))

    # H9a：字重轴上 CER 是否随笔画变粗而单调上升
    print("\n【H9a】字重轴单调性检验（RQ8 机制解释的直接检验）")
    for s in sizes:
        seq = [(w, mean(x["cer"] for x in cells[(s, w)].values()))
               for w in WEIGHT_ORDER if (s, w) in cells]
        if len(seq) < 3:
            continue
        vals = [v for _, v in seq]
        mono = all(b >= a for a, b in zip(vals, vals[1:]))
        print(f"  S={s}: " + "  ".join(f"{w.split('_')[1]}={v:.3f}" for w, v in seq))
        print(f"        由细到粗单调上升？{'是' if mono else '否'}")

        base_cell = cells.get((s, BASE), {})
        for thin in ("Sans_Thin", "Sans_Light"):
            if (s, thin) not in cells or not base_cell:
                continue
            pids = sorted(set(base_cell) & set(cells[(s, thin)]))
            d, t = paired([cells[(s, thin)][p]["cer"] for p in pids],
                          [base_cell[p]["cer"] for p in pids])
            better = "优于基线" if d < 0 else "劣于基线"
            print(f"        {thin} vs Regular: ΔCER={d:+.4f} t={t:+.2f} → {better}")

    # 与 RQ8 一致的胜出判据
    print(f"\n对基线 {BASE} 的配对比较")
    print(f"{'字号':<6}{'字体':<16}{'ΔCER':<12}{'t':<10}{'Δeff%':<12}{'t':<10}{'判定':<14}")
    print("-" * 80)
    any_win = False
    for s in sizes:
        base_cell = cells.get((s, BASE), {})
        if not base_cell:
            continue
        for f in fonts:
            if f == BASE or cov.get(f, 1.0) < 0.99:
                continue
            pids = sorted(set(base_cell) & set(cells.get((s, f), {})))
            if len(pids) < 2:
                continue
            dc, tc = paired([cells[(s, f)][p]["cer"] for p in pids],
                            [base_cell[p]["cer"] for p in pids])
            de, te = paired([cells[(s, f)][p]["effective_chars"] for p in pids],
                            [base_cell[p]["effective_chars"] for p in pids])
            beff = mean(base_cell[p]["effective_chars"] for p in pids)
            rel = de / beff if beff else 0.0
            win_leg = (-dc) >= CER_MARGIN and (-tc) >= T_CRIT
            win_eff = rel >= EFF_MARGIN and te >= T_CRIT
            verdict = ("密度合成胜出" if win_eff else
                       "仅可辨性胜出" if win_leg else "未胜出")
            any_win = any_win or win_eff or win_leg
            print(f"{s:<6}{f:<16}{dc:<+12.4f}{tc:<+10.2f}"
                  f"{rel * 100:<+12.2f}{te:<+10.2f}{verdict:<14}")

    print()
    print("→ 存在胜出配置，字体维度有优化空间，须修正结论。" if any_win else
          "→ 无任何字体达到预注册门槛，字体维度无优化空间。")


if __name__ == "__main__":
    main()
