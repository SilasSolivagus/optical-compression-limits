#!/usr/bin/env python3
"""RQ6 判读：分辨率档位本身是否影响准确率。

判据取自 docs/研究方案.md，跑前写定：
  同一文本下 1280 的 CER 比 1024 高出 >= 0.05 且 t >= 2  → 反常源于档位本身
  否则                                                    → 反常源于内容量差异

附带检验「画布占用率」这一解释：同样的文本在更大画布上更稀疏，
若留白本身是原因，则占用率与 CER 应负相关。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/rq6_tier_anomaly.jsonl")
THRESHOLD = 0.05        # 预注册判据
T_CRIT = 2.0


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    # (文本长度, 段落) -> {画布: 记录}
    cells: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        cells[(r["length"], r["passage_id"])][r["canvas"]] = r

    lengths = sorted({r["length"] for r in rows})
    canvases = sorted({r["canvas"] for r in rows})

    for L in lengths:
        print(f"文本长度 L = {L}")
        print(f"  {'画布':<8}{'视觉token':<12}{'n':<6}{'CER':<10}{'占用率':<10}")
        for c in canvases:
            vals = [cell[c] for k, cell in cells.items() if k[0] == L and c in cell]
            if not vals:
                continue
            print(f"  {c:<8}{vals[0]['vision_tokens']:<12}{len(vals):<6}"
                  f"{mean(v['cer'] for v in vals):<10.3f}"
                  f"{mean(v['fill_ratio'] for v in vals):<10.3f}")

        pairs = [(cell[1280]["cer"], cell[1024]["cer"])
                 for k, cell in cells.items()
                 if k[0] == L and 1280 in cell and 1024 in cell]
        if len(pairs) > 1:
            d = [a - b for a, b in pairs]
            t = mean(d) / (stdev(d) / math.sqrt(len(d))) if stdev(d) > 0 else float("nan")
            verdict = ("档位本身" if mean(d) >= THRESHOLD and t >= T_CRIT else "不显著")
            print(f"  1280 − 1024  配对 n={len(pairs)}  "
                  f"差值={mean(d):+.4f}  t={t:+.2f}  → {verdict}")
        print()

    xs = [r["fill_ratio"] for r in rows]
    ys = [r["cer"] for r in rows]
    mx, my = mean(xs), mean(ys)
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    r_ = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / den
    print(f"占用率与 CER 的相关：Pearson r = {r_:+.4f}，n = {len(rows)}")
    print("判读：r 接近 0 则留白不是原因。")


if __name__ == "__main__":
    main()
