#!/usr/bin/env python3
"""RQ12 判读：§3.8 的容量结论，会不会其实是位置效应？

两条互相独立的臂：
  A 固定 800 字，只变位置（顶/中/底）——位置是唯一变量
  B 固定顶部起，只变字数——字数是唯一变量

判据（docs/研究方案.md，跑前写定）：
  位置间最大 CER 差 >= 0.05 且 t >= 2 → 位置效应真实，§3.8 须限定
  < 0.05                              → 位置可忽略，§3.8 成立

**注意判据有一处缺口**：预注册未定义「差 >= 0.05 但 t < 2」的情形。
落入该区间时本脚本判为「未确立」，既不宣称存在也不宣称可忽略，
并照常给出位置能解释多少填充效应的定量分解。
该缺口是预注册本身的疏漏，此处如实标注，不事后改判据。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/rq12_position.jsonl")
POSITIONS = ["top", "middle", "bottom"]
FILLS = ["fill_800", "fill_2000", "fill_4000", "fill_8000", "fill_max"]
MARGIN, T_CRIT = 0.05, 2.0


def paired(a: dict, b: dict, key: str = "cer") -> tuple[float, float, int]:
    ids = sorted(set(a) & set(b))
    v = [a[i][key] - b[i][key] for i in ids]
    if len(v) < 2 or stdev(v) == 0:
        return (mean(v) if v else 0.0), float("nan"), len(v)
    return mean(v), mean(v) / (stdev(v) / math.sqrt(len(v))), len(v)


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    cells: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        cells[(r["lang"], r["arm"], r["condition"])][r["sample_id"]] = r

    for lang in sorted({r["lang"] for r in rows}):
        print(f"\n{'=' * 68}\n=== {lang} ===")

        print("\nA 臂 · 固定 800 字，只变位置")
        print(f"{'位置':<10}{'n':<5}{'CER':<10}{'length_ratio':<14}")
        for p in POSITIONS:
            v = cells[(lang, "A", p)]
            if v:
                print(f"{p:<10}{len(v):<5}{mean(r['cer'] for r in v.values()):<10.4f}"
                      f"{mean(r['length_ratio'] for r in v.values()):<14.3f}")

        top, bot = cells[(lang, "A", "top")], cells[(lang, "A", "bottom")]
        if not (top and bot):
            continue

        # 可靠性门：CER 钳在 1.0，重复幻觉一旦普遍，位置与容量的信号即被淹没，
        # 此时任何比较都测不出所设计的变量。判据在此之前先行。
        lr = mean(r["length_ratio"] for v in
                  (cells[(lang, "A", p)] for p in POSITIONS) for r in v.values())
        hal = sum(1 for v in (cells[(lang, "A", p)] for p in POSITIONS)
                  for r in v.values() if r["length_ratio"] > 1.5)
        tot = sum(len(cells[(lang, "A", p)]) for p in POSITIONS)
        if lr > 1.5 or hal / tot > 0.25:
            print(f"\n  ⚠ 该语言的 A 臂被重复幻觉主导"
                  f"（平均 length_ratio {lr:.2f}，幻觉 {hal}/{tot}）。")
            print("    CER 钳在 1.0，崩溃与认错字同分，位置与容量的信号已被淹没。")
            print("    **本语言的 RQ12 结果不可用于任何判据，下列数字仅作记录。**")

        d, t, n = paired(bot, top)
        if d >= MARGIN and t >= T_CRIT:
            verdict = "位置效应真实存在 → §3.8 须限定"
        elif d < MARGIN:
            verdict = "位置效应可忽略 → §3.8 成立"
        else:
            verdict = "未确立（效应量过门槛但 t 未过，预注册未覆盖此格）"
        print(f"\n  底部 − 顶部：{d:+.4f}  配对 t={t:+.2f}  n={n}")
        print(f"  预注册判据（>=0.05 且 t>=2）→ {verdict}")

        print("\nB 臂 · 固定顶部起，只变字数")
        print(f"{'条件':<12}{'n':<5}{'装下字数':<11}{'CER':<10}{'length_ratio':<14}")
        for c in FILLS:
            v = cells[(lang, "B", c)]
            if v:
                print(f"{c:<12}{len(v):<5}"
                      f"{mean(r['chars_rendered'] for r in v.values()):<11.0f}"
                      f"{mean(r['cer'] for r in v.values()):<10.4f}"
                      f"{mean(r['length_ratio'] for r in v.values()):<14.3f}")

        # 定量分解：若填满时各位置的错误率就是 A 臂那三档，能解释多少？
        full = cells[(lang, "B", "fill_max")]
        if not full:
            continue
        vals = [mean(r["cer"] for r in cells[(lang, "A", p)].values())
                for p in POSITIONS if cells[(lang, "A", p)]]
        pred, obs, base = mean(vals), mean(r["cer"] for r in full.values()), vals[0]
        share = (pred - base) / (obs - base) if obs > base else float("nan")
        print(f"\n  位置效应能解释多少「填满 − 800字」的差距：")
        print(f"    位置模型预测填满时的 CER = {pred:.4f}（A 臂三档的平均）")
        print(f"    实测填满 CER            = {obs:.4f}")
        print(f"    → 位置可解释 {share:.1%}，其余 {1 - share:.1%} 归识别容量")

        # 拐点：CER 首次超过 0.05 的填充档
        knee = None
        for prev, cur in zip(FILLS, FILLS[1:]):
            a, b = cells[(lang, "B", prev)], cells[(lang, "B", cur)]
            if a and b and mean(r["cer"] for r in a.values()) < 0.05 <= \
                    mean(r["cer"] for r in b.values()):
                knee = (mean(r["chars_rendered"] for r in a.values()),
                        mean(r["chars_rendered"] for r in b.values()))
        if knee:
            print(f"  近乎无损的上限：{knee[0]:.0f} 字（CER<0.05），"
                  f"到 {knee[1]:.0f} 字已越过该门槛")


if __name__ == "__main__":
    main()
