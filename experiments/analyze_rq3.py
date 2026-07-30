#!/usr/bin/env python3
"""判读 RQ3：按预注册判据裁定语言先验的贡献。

判据取自 docs/研究方案.md，在实验运行前写定：
  C - A <= 0.05          语言先验可忽略 → 编码路线可行
  C - A >= 0.20          语言先验主导   → 编码路线不成立
  介于两者之间           部分依赖       → 按差值折算可用密度上限

本脚本不得修改判据。若需修改，应先在研究方案中说明理由并提交，
使 git 历史保留改动痕迹。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/rq3_language_prior.jsonl")

THRESHOLD_NEGLIGIBLE = 0.05
THRESHOLD_DOMINANT = 0.20


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        print("无数据")
        return

    by_group: dict[str, list[float]] = defaultdict(list)
    by_group_font: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r["cer"])
        by_group_font[(r["group"], r["font_size"])].append(r["cer"])

    groups = sorted(by_group)
    fonts = sorted({r["font_size"] for r in rows})

    print(f"数据点 {len(rows)}\n")
    print("各组 CER（越低越好）")
    print(f"{'组':<12}{'均值':<10}{'标准差':<10}{'n':<6}")
    for g in groups:
        vs = by_group[g]
        sd = stdev(vs) if len(vs) > 1 else 0.0
        print(f"{g:<12}{mean(vs):<10.3f}{sd:<10.3f}{len(vs):<6}")

    print("\n按字号分解")
    print(f"{'组':<12}" + "".join(f"S={s:<8}" for s in fonts))
    for g in groups:
        line = f"{g:<12}"
        for s in fonts:
            vs = by_group_font.get((g, s))
            line += f"{mean(vs):<10.3f}" if vs else f"{'—':<10}"
        print(line)

    a = next((g for g in groups if g.startswith("A")), None)
    c = next((g for g in groups if g.startswith("C")), None)
    b = next((g for g in groups if g.startswith("B")), None)
    if not (a and c):
        print("\n缺少 A 或 C 组，无法裁定")
        return

    delta_ca = mean(by_group[c]) - mean(by_group[a])
    print(f"\nC - A = {delta_ca:+.3f}")
    if b:
        print(f"B - A = {mean(by_group[b]) - mean(by_group[a]):+.3f}"
              f"   （B 保留局部字形组合，用于区分句法先验与共现先验）")

    print("\n裁定（判据为预注册，不得事后修改）：")
    if delta_ca <= THRESHOLD_NEGLIGIBLE:
        print(f"  C-A={delta_ca:.3f} <= {THRESHOLD_NEGLIGIBLE}")
        print("  → 语言先验贡献可忽略。编码路线可行，进入 RQ4 测容量上限。")
    elif delta_ca >= THRESHOLD_DOMINANT:
        print(f"  C-A={delta_ca:.3f} >= {THRESHOLD_DOMINANT}")
        print("  → 语言先验主导。编码路线不成立。")
        print("     本研究止于报告，不再构造编码规范。")
        print("     另一重含义：在真实文本上测得的 OCR 精度被语言模型补全所抬高，")
        print("     该现象超出光学压缩本身，是对 OCR 评测范式的质疑。")
    else:
        usable = 1 - delta_ca
        print(f"  {THRESHOLD_NEGLIGIBLE} < C-A={delta_ca:.3f} < {THRESHOLD_DOMINANT}")
        print(f"  → 部分依赖语言先验。非语言编码的可用密度上限约为真实文本的 {usable:.0%}。")

    hall = [r for r in rows if r["length_ratio"] and r["length_ratio"] > 1.5]
    if hall:
        cnt: dict[str, int] = defaultdict(int)
        for r in hall:
            cnt[r["group"]] += 1
        print(f"\n重复幻觉 {len(hall)} 例：" + "，".join(f"{g} {cnt[g]}" for g in sorted(cnt)))
        print("  CER 钳在 1.0，幻觉与完全失败同分，此处单列以免误读。")


if __name__ == "__main__":
    main()
