#!/usr/bin/env python3
"""RQ2 判读：书写系统对每张画布信息送达量的影响。

**预注册要点：控制变量是比特信息量，不是字符数。**
拉丁字母字形简单，CER 必然低于汉字，但每字符携带的信息也少得多。
只比 CER 会得出错误结论——本脚本因此把 CER 与 delivered_bits 分开报告，
**判据只看 B 臂（画布填满）的 delivered_bits。**

两种比特口径并列（zlib 为主，unigram 为辅）。
若二者结论不一致，按预注册以「结论不稳健」论处，不择优取用。

判据：某语言在任一字号上 delivered_bits 高出另一语言 >=10% 且 t>=2
      → 书写系统是一个真实的优化维度
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/rq2_writing_system.jsonl")
INFO = Path("results/rq2_info_density.json")
MARGIN = 0.10
T_CRIT = 2.0


def welch_t(a: list[float], b: list[float]) -> float:
    """两组样本不配对（中英文段落无对应关系），用 Welch t。"""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va, vb = stdev(a) ** 2 / len(a), stdev(b) ** 2 / len(b)
    return (mean(a) - mean(b)) / math.sqrt(va + vb) if va + vb > 0 else float("nan")


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    if INFO.exists():
        info = json.loads(INFO.read_text(encoding="utf-8"))
        print("每字符信息量（由语料自身估计）")
        for lang, v in info.items():
            print(f"  {lang}: unigram {v['unigram_entropy']:.2f} bit  "
                  f"zlib {v['zlib_bits']:.2f} bit")

    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["arm"], r["font_size"], r["lang"])].append(r)

    sizes = sorted({r["font_size"] for r in rows})
    langs = sorted({r["lang"] for r in rows})

    for arm, title in (("A", "A 臂 · 等字符数（各 800 字符）"),
                       ("B", "B 臂 · 画布填满")):
        if not any(k[0] == arm for k in cells):
            continue
        print(f"\n{'=' * 70}\n{title}")
        for metric, fmt in (("chars_rendered", "{:<12.0f}"),
                            ("cer", "{:<12.4f}"),
                            ("delivered_chars", "{:<12.1f}"),
                            ("delivered_bits_zlib", "{:<12.0f}"),
                            ("delivered_bits_unigram", "{:<12.0f}")):
            print(f"\n{metric}")
            print(f"{'字号':<8}" + "".join(f"{l:<14}" for l in langs))
            for s in sizes:
                vals = []
                for l in langs:
                    c = cells.get((arm, s, l), [])
                    vals.append(mean(x[metric] for x in c) if c else float("nan"))
                print(f"{s:<8}" + "".join(fmt.format(v) for v in vals))

    if len(langs) != 2:
        print("\n⚠ 语言数不为 2，跳过判据比较")
        return
    a, b = langs

    print(f"\n{'=' * 70}")
    print(f"判据比较（只看 B 臂，{a} vs {b}）")
    print(f"{'字号':<8}{'口径':<12}{'相对差%':<12}{'Welch t':<12}{'判定':<12}")
    print("-" * 62)
    any_win = False
    verdicts = {}
    for s in sizes:
        for metric, tag in (("delivered_bits_zlib", "zlib"),
                            ("delivered_bits_unigram", "unigram")):
            va = [x[metric] for x in cells.get(("B", s, a), [])]
            vb = [x[metric] for x in cells.get(("B", s, b), [])]
            if not va or not vb:
                continue
            rel = (mean(va) - mean(vb)) / mean(vb) if mean(vb) else 0.0
            t = welch_t(va, vb)
            win = abs(rel) >= MARGIN and abs(t) >= T_CRIT
            any_win = any_win or win
            verdicts[(s, tag)] = (rel > 0, win)
            winner = f"{a} 高" if rel > 0 else f"{b} 高"
            print(f"{s:<8}{tag:<12}{rel * 100:<+12.2f}{t:<+12.2f}"
                  f"{(winner if win else '不显著'):<12}")

    # 两种口径是否给出一致结论
    inconsistent = [s for s in sizes
                    if (s, "zlib") in verdicts and (s, "unigram") in verdicts
                    and verdicts[(s, "zlib")] != verdicts[(s, "unigram")]]
    print()
    if inconsistent:
        print(f"⚠ 字号 {inconsistent} 上两种比特口径结论不一致。")
        print("  按预注册，此情形判为「结论不稳健」，不择优取用。")
    elif any_win:
        print("→ 书写系统显著影响每张画布的信息送达量，是一个真实的优化维度。")
    else:
        print("→ 两种书写系统的信息送达量无显著差异。")
        print("  书写系统不构成优化空间，中文上得到的结论可推广。")


if __name__ == "__main__":
    main()
