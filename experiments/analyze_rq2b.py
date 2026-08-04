#!/usr/bin/env python3
"""RQ2b 判读：送达天花板是字形可辨性，还是识别容量？

**判据只看英文臂**（预注册如此），因为只有英文能在字号缩小时保持字形可辨，
从而把「字形可辨性」这一因素从「容量」中分离出来。

跑前写定的排除规则：mean(length_ratio) < 0.75 判为解码器受限，不参与比较。

判据（docs/研究方案.md）：
  英文有效格最大值比其字号 16 的值高 >=20% 且 t>=2  → 解释 A，字形可辨性说成立
  高 <10%，或不显著                                  → 解释 B，存在容量天花板
  介于 10%~20%                                       → 不作定性宣称

**中文臂只作内部的字号曲线用，不与 RQ2 的中文数字比较**——
长语料取自中文维基整篇正文，混有大量繁体字（12.4% 的字符不在短语料常用集内，
短语料仅 2.1%）。按 RQ5b，未见过的字形会使 CER 崩溃，故两份语料难度不可比。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SRC = Path("results/rq2b_ceiling.jsonl")
INFO = Path("results/rq2b_info_density.json")
LR_FLOOR = 0.75          # 预注册的解码器受限门槛
REF_SIZE = 16            # 判据的参照字号
GAIN_HIGH, GAIN_LOW = 0.20, 0.10
T_CRIT = 2.0
METRICS = (("delivered_bits_zlib", "zlib"), ("delivered_bits_unigram", "unigram"))


def paired_t(a: dict[int, float], b: dict[int, float]) -> float:
    ids = sorted(set(a) & set(b))
    d = [a[i] - b[i] for i in ids]
    if len(d) < 2 or stdev(d) == 0:
        return float("nan")
    return mean(d) / (stdev(d) / math.sqrt(len(d)))


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["lang"], r["font_size"])].append(r)

    if INFO.exists():
        print("每字符信息量（由语料自身估计，两口径偏向相反，真值夹在中间）")
        for lang, v in json.loads(INFO.read_text(encoding="utf-8")).items():
            print(f"  {lang}: unigram {v['unigram_entropy']:.2f}  zlib {v['zlib_bits']:.2f}")

    valid: dict[str, list[int]] = {}
    for lang in sorted({r["lang"] for r in rows}):
        sizes = sorted({s for l, s in cells if l == lang}, reverse=True)
        print(f"\n=== {lang} ===")
        print(f"{'字号':<6}{'n':<5}{'渲染字数':<11}{'溢出':<9}{'CER':<9}"
              f"{'lr':<8}{'zlib bit':<11}{'uni bit':<11}{'判':<10}")
        ok = []
        for s in sizes:
            v = cells[(lang, s)]
            lr = mean(r["length_ratio"] for r in v)
            ov = sum(1 for r in v if r["overflowed"])
            limited = lr < LR_FLOOR
            if not limited:
                ok.append(s)
            print(f"{s:<6}{len(v):<5}{mean(r['chars_rendered'] for r in v):<11.0f}"
                  f"{f'{ov}/{len(v)}':<9}{mean(r['cer'] for r in v):<9.3f}{lr:<8.2f}"
                  f"{mean(r['delivered_bits_zlib'] for r in v):<11.0f}"
                  f"{mean(r['delivered_bits_unigram'] for r in v):<11.0f}"
                  f"{'解码器受限' if limited else '有效':<10}")
        valid[lang] = ok
        if len(ok) < len(sizes):
            print(f"  排除 {sorted(set(sizes) - set(ok))}：输出长度不足参考的 "
                  f"{LR_FLOOR:.0%}，约束是解码器而非图像")

    print(f"\n{'=' * 66}\n判据（预注册：只看英文臂）")
    if "en" not in valid or REF_SIZE not in valid["en"]:
        print("英文臂数据不全，无法判读")
        return

    verdicts = []
    for metric, tag in METRICS:
        peak = max(valid["en"], key=lambda s: mean(r[metric] for r in cells[("en", s)]))
        pv = {r["sample_id"]: r[metric] for r in cells[("en", peak)]}
        rv = {r["sample_id"]: r[metric] for r in cells[("en", REF_SIZE)]}
        gain = (mean(pv.values()) - mean(rv.values())) / mean(rv.values())
        t = paired_t(pv, rv)
        if gain >= GAIN_HIGH and t >= T_CRIT:
            v = "A"
        elif gain < GAIN_LOW or t < T_CRIT:
            v = "B"
        else:
            v = "-"
        verdicts.append(v)
        print(f"  {tag:<8} 峰值 S={peak}  {mean(pv.values()):.0f} vs "
              f"S{REF_SIZE} {mean(rv.values()):.0f}  {gain:+.1%}  配对 t={t:+.2f}  → 解释 {v}")

    print()
    if len(set(verdicts)) > 1:
        print("⚠ 两种比特口径给出不同解释，按预注册判为「结论不稳健」。")
    elif verdicts[0] == "B":
        print("→ 解释 B：字号继续缩小并未换来更多送达比特，存在与字形可辨性无关的容量天花板。")
        print("  头条结论「瓶颈是字形可辨最小尺寸，不是编码器容量」须修正为：")
        print("  字形可辨性与识别容量**两者都构成约束**，何者先binding取决于书写系统。")
    elif verdicts[0] == "A":
        print("→ 解释 A：字形可辨性说成立，头条结论保住。")
    else:
        print("→ 增益落在 10%~20% 之间，按预注册不作定性宣称。")

    print(f"\n{'=' * 66}\n每视觉 token 的送达比特（1024 画布 = 256 token）")
    for lang in valid:
        if not valid[lang]:
            continue
        peak = max(valid[lang],
                   key=lambda s: mean(r["delivered_bits_zlib"] for r in cells[(lang, s)]))
        b = mean(r["delivered_bits_zlib"] for r in cells[(lang, peak)])
        print(f"  {lang}: 峰值 S={peak}  {b:.0f} bit/画布 = {b / 256:.0f} bit/token")


if __name__ == "__main__":
    main()
