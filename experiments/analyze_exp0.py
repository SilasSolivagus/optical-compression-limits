#!/usr/bin/env python3
"""判读 exp0：识别错误的瓶颈是「看不清」还是「装不下」。

方法：把 CER 的变化拆到两个自变量上。
  固定字符数 N，看 CER 随字号 S 的变化幅度  → S 效应（清晰度的影响）
  固定字号 S，看 CER 随字符数 N 的变化幅度  → N 效应（信息量的影响）

判读：
  S 效应显著大于 N 效应  → 分辨率限制，优化字形与排版有效
  N 效应显著大于 S 效应  → 容量限制，排版怎么调都无效
  两者相当              → 混合，需要更细的扫描才能分离
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

SRC = Path("results/exp0_diagnostic.jsonl")


def load() -> list[dict]:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 溢出组合的信息量不受控，排除出主分析
    return [r for r in rows if not r["overflowed"] and r["cer"] is not None]


def spread(values: list[float]) -> float:
    return max(values) - min(values) if len(values) >= 2 else 0.0


def main() -> None:
    rows = load()
    if not rows:
        print("没有有效数据（全部溢出或文件为空）")
        return
    print(f"有效数据点 {len(rows)}（已排除溢出组合）\n")

    # ---- CER 矩阵 ----
    cell: dict[tuple[int, int], list[float]] = defaultdict(list)
    for r in rows:
        cell[(r["n_chars"], r["font_size"])].append(r["cer"])
    ns = sorted({n for n, _ in cell})
    ss = sorted({s for _, s in cell})

    print("CER 矩阵（行=字符数 N，列=字号 S，空白=溢出未测）")
    print("      " + "".join(f"S={s:<7}" for s in ss))
    for n in ns:
        line = f"N={n:<5}"
        for s in ss:
            vs = cell.get((n, s))
            line += f"{mean(vs):<9.3f}" if vs else f"{'—':<9}"
        print(line)

    # ---- 两个效应 ----
    s_effects = [spread([mean(cell[(n, s)]) for s in ss if (n, s) in cell]) for n in ns]
    s_effects = [e for e in s_effects if e > 0]
    n_effects = [spread([mean(cell[(n, s)]) for n in ns if (n, s) in cell]) for s in ss]
    n_effects = [e for e in n_effects if e > 0]

    s_eff = mean(s_effects) if s_effects else 0.0
    n_eff = mean(n_effects) if n_effects else 0.0

    print(f"\nS 效应（固定 N，CER 随字号的平均变化幅度）= {s_eff:.3f}")
    print(f"N 效应（固定 S，CER 随字符数的平均变化幅度）= {n_eff:.3f}")

    print("\n判读：")
    if s_eff == 0 and n_eff == 0:
        print("  数据不足以分离两个效应——每个 N 或 S 至少要有两个可比的格子。")
    elif s_eff > n_eff * 1.5:
        print("  → 分辨率限制。字号是主导因素，优化字形与排版有实质空间。")
        print("     后续应投入渲染策略研究。")
    elif n_eff > s_eff * 1.5:
        print("  → 容量限制。信息量是主导因素，字号影响很小。")
        print("     编码器容量是硬上限，排版怎么调都无效——不应投入渲染策略研究。")
    else:
        print("  → 两个效应量级相当，无法判定。需要更细的扫描或更多语料。")

    # ---- 幻觉检查 ----
    hi = [r for r in rows if r["length_ratio"] and r["length_ratio"] > 1.5]
    lo = [r for r in rows if r["length_ratio"] is not None and r["length_ratio"] < 0.5]
    print(f"\n输出异常：重复幻觉（长度比>1.5）{len(hi)} 例，"
          f"识别不出（长度比<0.5）{len(lo)} 例")
    if hi:
        print("  注意：CER 钳在 1.0，幻觉与完全失败同分，需靠长度比区分。")

    # ---- 容量标定 ----
    caps: dict[int, int] = {}
    for r in json.loads("[" + ",".join(SRC.read_text(encoding="utf-8").splitlines()) + "]"):
        s = r["font_size"]
        caps[s] = max(caps.get(s, 0), r["chars_rendered"])
    print("\n各字号实测容量上限（1024² 画布）：")
    for s in sorted(caps):
        print(f"  字号 {s:>2}  约 {caps[s]:>5} 字")


if __name__ == "__main__":
    main()
