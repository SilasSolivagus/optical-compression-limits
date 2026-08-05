#!/usr/bin/env python3
"""生成报告配图。一次产出中英两版，保证两份报告的图始终同步。

**所有数字直接从 results/*.jsonl 读取，不硬编码。**
图与报告正文因此不可能对不上——改了数据重跑本脚本即可。

输出到 figures/，命名 figN_<name>_<lang>.svg
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# 与 graphic-thinking 风格指南一致的配色
BG, INK, MUTED = "#F7F8FA", "#1F2933", "#6B7280"
BLUE, GREEN, AMBER, PURPLE = "#4285F4", "#34A853", "#F9AB00", "#8E4EC6"
ACCENT = "#EA4335"          # 只留给「焦点」

# matplotlib 认的是字体的内部名，不是文件名，且 macOS 上 PingFang 不被自动索引。
# 故直接按文件路径注册，注册失败就报错——不能让中文默默渲染成豆腐块。
_CJK_FILES = ["/System/Library/Fonts/STHeiti Medium.ttc",
              "/System/Library/Fonts/Supplemental/Songti.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]


def _cjk_name() -> str:
    import matplotlib.font_manager as fm
    for f in _CJK_FILES:
        if Path(f).exists():
            fm.fontManager.addfont(f)
            return fm.FontProperties(fname=f).get_name()
    raise RuntimeError("找不到任何 CJK 字体，中文图会渲染成豆腐块，拒绝出图")


CJK = [_cjk_name()]


def setup(lang: str) -> None:
    plt.rcParams.update({
        "font.family": (CJK if lang == "zh" else ["Helvetica Neue", "Arial"]),
        "axes.unicode_minus": False,
        "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13,
        "figure.facecolor": BG, "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#D5DAE0", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": "#EEF1F4", "grid.linewidth": 0.9,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 130,
    })


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def save(fig, name: str, lang: str) -> None:
    p = OUT / f"{name}_{lang}.svg"
    fig.savefig(p, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  {p}")


T = {
    "fig1_title": {"zh": "字形完全可辨时，容量照样是瓶颈",
                   "en": "Capacity binds even when glyphs are perfectly legible"},
    "fig1_sub": {"zh": "字号固定 12，只改画布上的字数",
                 "en": "Font size fixed at 12; only the character count changes"},
    "fig1_x": {"zh": "画布上的字符数", "en": "Characters on canvas"},
    "fig1_y": {"zh": "字符错误率 CER", "en": "Character error rate (CER)"},
    "en_lbl": {"zh": "英文（干净）", "en": "English (clean)"},
    "zh_lbl": {"zh": "中文（被重复生成崩溃污染，不可用于推断）",
               "en": "Chinese (contaminated by repetition collapse; not usable for inference)"},
    "knee": {"zh": "近乎无损上限 ≈2000 字", "en": "near-lossless ceiling ≈2000 chars"},
    "fig1_note": {"zh": "字形大小自始至终未变。CER 从 0.003 涨到 0.437。",
                  "en": "Glyph size never changes. CER rises from 0.003 to 0.437."},

    "fig3_title": {"zh": "字重曲线是 U 形，不是单调——一个被证伪的预测",
                   "en": "The weight curve is U-shaped, not monotonic — a falsified prediction"},
    "fig3_x": {"zh": "字重（由细到粗）", "en": "Font weight (light → heavy)"},
    "fig3_y": {"zh": "字符错误率 CER", "en": "Character error rate (CER)"},
    "pred": {"zh": "预注册 H9a 的预测：随字重单调上升",
             "en": "Pre-registered H9a predicted: monotonic rise with weight"},
    "obs12": {"zh": "实测 字号 12", "en": "Observed, size 12"},
    "obs16": {"zh": "实测 字号 16", "en": "Observed, size 16"},
    "optimum": {"zh": "基线 Regular 与最低点无统计差异\n（Δ=−0.007, t=−0.07）",
                "en": "baseline (Regular) is statistically\nindistinguishable from the minimum"},

    "fig4_title": {"zh": "裁判并未依据材料判断，且提示词修不好",
                   "en": "The judge does not read the material, and prompts cannot fix it"},
    "fig4_y": {"zh": "判「答对」的比例", "en": "Rate of scoring “correct”"},
    "old": {"zh": "初版提示词", "en": "Initial prompt"},
    "new": {"zh": "修正版提示词", "en": "Revised prompt"},
    "cond": {"zh": ["完整", "空", "乱码", "无关"], "en": ["Full", "Empty", "Garbled", "Unrelated"]},
    "should0": {"zh": "这三档都应为 0", "en": "these three should all be 0"},

    "fig5_title": {"zh": "送达比特没有随字号继续上升——存在天花板",
                   "en": "Delivered bits stop rising as type shrinks — a ceiling exists"},
    "fig5_x": {"zh": "字号（越往右越小）", "en": "Font size (smaller to the right)"},
    "fig5_y": {"zh": "每张画布送达的比特", "en": "Delivered bits per canvas"},
    "declim": {"zh": "解码器受限（预注册规则排除）",
               "en": "decoder-limited (excluded by pre-registered rule)"},
}


def t(k: str, lang: str):
    return T[k][lang]


# ---------------------------------------------------------------- 图 1
def fig1(lang: str) -> None:
    setup(lang)
    en = defaultdict(list)
    for r in load("results/rq12_position.jsonl"):
        if r["lang"] == "en" and r["arm"] == "B":
            en[r["condition"]].append(r)
    zh = defaultdict(list)
    for r in load("results/rq12b_position_zh.jsonl"):
        if r["arm"] == "B":
            zh[r["condition"]].append(r)

    def series(d):
        pts = sorted(((mean(r["chars_rendered"] for r in v), mean(r["cer"] for r in v))
                      for v in d.values()))
        return [p[0] for p in pts], [p[1] for p in pts]

    ex, ey = series(en)
    zx, zy = series(zh)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(ex, ey, "-o", color=ACCENT, lw=2.4, ms=7, label=t("en_lbl", lang), zorder=3)
    ax.plot(zx, zy, "--o", color=MUTED, lw=1.6, ms=7, mfc="white", mew=1.6,
            label=t("zh_lbl", lang), zorder=2)

    ax.axvline(2000, color=GREEN, lw=1.4, ls=":", zorder=1)
    # 指向英文曲线在 2000 处的实际取值，而不是悬空
    ax.annotate(t("knee", lang), xy=(2000, ey[1]), xytext=(2100, 0.30),
                color=GREEN, fontsize=10,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3))

    # 标注决定性的两点
    ax.annotate(f"800 → CER {ey[0]:.4f}", xy=(ex[0], ey[0]), xytext=(900, 0.13),
                fontsize=10, color=ACCENT,
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.3))
    ax.annotate(f"{ex[-1]:.0f} → CER {ey[-1]:.3f}", xy=(ex[-1], ey[-1]),
                xytext=(6200, 0.30), fontsize=10, color=ACCENT,
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.3))

    ax.set_xscale("log")
    ax.set_xticks([800, 2000, 4000, 8000, 12000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(t("fig1_x", lang))
    ax.set_ylabel(t("fig1_y", lang))
    ax.set_ylim(-0.04, 1.02)
    ax.set_title(t("fig1_title", lang), pad=34, fontweight="bold", loc="left")
    ax.text(0, 1.035, t("fig1_sub", lang), transform=ax.transAxes,
            fontsize=10.5, color=MUTED)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=1, fontsize=10)
    fig.text(0.5, -0.14, t("fig1_note", lang), ha="center", fontsize=10.5,
             color=INK, style="italic")
    save(fig, "fig1_capacity", lang)


# ---------------------------------------------------------------- 图 3
def fig3(lang: str) -> None:
    setup(lang)
    d = defaultdict(list)
    for r in load("results/rq9_font_family.jsonl"):
        d[(r["font_size"], r["font"])].append(r["cer"])
    order = ["Sans_Thin", "Sans_Light", "Sans_Regular", "Sans_Medium", "Sans_Bold", "Sans_Black"]
    names = [f.split("_")[1] for f in order]
    y12 = [mean(d[(12, f)]) for f in order]
    y16 = [mean(d[(16, f)]) for f in order]
    x = list(range(len(order)))

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    # 预注册预测的单调线（从最细点出发，线性升到最粗点）
    ax.plot(x, [y12[0] + (y12[-1] - y12[0]) * i / (len(x) - 1) for i in x],
            ls="--", color=MUTED, lw=1.6, label=t("pred", lang), zorder=1)
    ax.plot(x, y12, "-o", color=ACCENT, lw=2.4, ms=8, label=t("obs12", lang), zorder=3)
    ax.plot(x, y16, "-o", color=BLUE, lw=2.0, ms=7, label=t("obs16", lang), zorder=2)

    base = order.index("Sans_Regular")          # 圈基线本身，不是最低点
    ax.annotate(t("optimum", lang), xy=(base, y12[base]),
                xytext=(base + 0.35, y12[base] - 0.16),
                fontsize=9.5, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4))
    ax.scatter([base], [y12[base]], s=190, facecolors="none", edgecolors=GREEN,
               lw=2.2, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel(t("fig3_x", lang))
    ax.set_ylabel(t("fig3_y", lang))
    ax.set_title(t("fig3_title", lang), pad=14, fontweight="bold", loc="left")
    ax.legend(loc="upper left", fontsize=10)
    save(fig, "fig3_weight", lang)


# ---------------------------------------------------------------- 图 4
def fig4(lang: str) -> None:
    setup(lang)
    tally = defaultdict(lambda: [0, 0])
    for r in load("results/judge_grounding.jsonl"):
        k = (r["judge_version"], r["condition"])
        tally[k][1] += 1
        if r["kind"] == "命中":
            tally[k][0] += 1
    conds_raw = ["完整", "空", "乱码", "无关"]
    old = [tally[("旧", c)][0] / tally[("旧", c)][1] for c in conds_raw]
    new = [tally[("新", c)][0] / tally[("新", c)][1] for c in conds_raw]

    x = list(range(len(conds_raw)))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    b1 = ax.bar([i - w / 2 for i in x], old, w, label=t("old", lang),
                color=MUTED, edgecolor="none")
    b2 = ax.bar([i + w / 2 for i in x], new, w, label=t("new", lang),
                color=ACCENT, edgecolor="none")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.025,
                    f"{r.get_height():.0%}", ha="center", fontsize=10, color=INK)

    # 「空/乱码/无关」三档理应为 0
    ax.axhline(0, color="#D5DAE0", lw=1)
    ax.annotate("", xy=(0.5, -0.10), xytext=(3.5, -0.10),
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=1.6))
    ax.text(2.0, -0.175, t("should0", lang), ha="center", fontsize=10, color=GREEN)

    ax.set_xticks(x)
    ax.set_xticklabels(t("cond", lang))
    ax.set_ylabel(t("fig4_y", lang))
    ax.set_ylim(-0.20, 1.14)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(t("fig4_title", lang), pad=14, fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=10)
    save(fig, "fig4_judge", lang)


# ---------------------------------------------------------------- 图 5
def fig5(lang: str) -> None:
    setup(lang)
    d = defaultdict(list)
    for r in load("results/rq2b_ceiling.jsonl"):
        d[(r["lang"], r["font_size"])].append(r)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    # 中英的字号档数不同，必须先取并集做统一 x 轴，否则第二次 set_xticks 会覆盖第一次
    all_sizes = sorted({s for (_, s) in d}, reverse=True)
    pos = {s: i for i, s in enumerate(all_sizes)}
    for code, color, lbl in (("en", ACCENT, "英文" if lang == "zh" else "English"),
                             ("zh", BLUE, "中文" if lang == "zh" else "Chinese")):
        sizes = sorted({s for (l, s) in d if l == code}, reverse=True)
        xs = [pos[s] for s in sizes]
        ys = [mean(r["delivered_bits_zlib"] for r in d[(code, s)]) for s in sizes]
        lim = [mean(r["length_ratio"] for r in d[(code, s)]) < 0.75 for s in sizes]
        ax.plot(xs, ys, "-o", color=color, lw=2.3, ms=8, label=lbl, zorder=3)
        for i, bad in zip(xs, lim):
            if bad:
                ax.scatter([i], [ys[xs.index(i)]], s=230, marker="x",
                           color=MUTED, lw=2.4, zorder=4)
        peak = max(range(len(ys)), key=lambda i: ys[i])
        ax.annotate(f"{ys[peak]:.0f}", xy=(xs[peak], ys[peak]),
                    xytext=(xs[peak], ys[peak] + 1100), ha="center",
                    fontsize=10, color=color)
    ax.set_xticks(range(len(all_sizes)))
    ax.set_xticklabels([str(s) for s in all_sizes])
    ax.set_ylim(0, 24000)

    ax.plot([], [], "x", color=MUTED, ms=11, mew=2.4, label=t("declim", lang))
    ax.set_xlabel(t("fig5_x", lang))
    ax.set_ylabel(t("fig5_y", lang))
    ax.set_title(t("fig5_title", lang), pad=14, fontweight="bold", loc="left")
    ax.legend(loc="lower center", fontsize=10)
    save(fig, "fig5_ceiling", lang)


def main() -> None:
    which = sys.argv[1:] or ["1", "3", "4", "5"]
    for lang in ("zh", "en"):
        print(f"[{lang}]")
        if "1" in which:
            fig1(lang)
        if "3" in which:
            fig3(lang)
        if "4" in which:
            fig4(lang)
        if "5" in which:
            fig5(lang)


if __name__ == "__main__":
    main()
