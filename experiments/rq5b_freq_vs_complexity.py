#!/usr/bin/env python3
"""RQ5b：字符的「生僻程度」与「字形复杂度」，哪一个才是识别失败的原因？

第一版 RQ5 的设计有混淆变量：按墨点数分层，误以为在测复杂度，
实则候选池取自 Unicode 码位区间，绝大多数是生僻字。
所谓「简单层」是「笔画少但同样生僻」，因此三层全部失败（CER≈0.95），
测出的是生僻度而非复杂度。该缺陷如实记录，不删除首版数据。

本版改为 2×2 设计，把两个因素拆开：

              简单字形          复杂字形
  常用字      语料内高频+墨点少   语料内高频+墨点多
  生僻字      语料外+墨点少       语料外+墨点多

关键控制：两个频率组的墨点分布必须可比。做法是先求两组墨点范围的交集，
只在交集区间内取样并按中位数二分——否则「生僻组普遍墨点更多」这一点
本身又会成为新的混淆。

区分的实际意义：
  若主因是「没见过」→ 常用字中的复杂字仍可用作编码符号
  若主因是「笔画多」→ 连常用复杂字也不能用
"""
from __future__ import annotations

import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoTokenizer

from sepia import SEED
from sepia.eval import char_error_rate, length_ratio, load_passages
from sepia.render import RenderConfig, render_text

CANVAS = 1024
N_CHARS = 800
FONT_SIZES = [16, 22]        # 12 已知全线失败，不再浪费机时
N_TRIALS = 6
PROBE_SIZE = 48
MIN_FREQ = 3                 # 语料中出现次数达此值判为「常用」
RARE_SCAN = [(0x4E00, 0x9FA0)]
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
FONT_PATH = os.environ["SEPIA_FONT_PATH"]
OUT = Path("results/rq5b_freq_vs_complexity.jsonl")


def glyph_ink(font, ch: str) -> tuple[int, bytes]:
    img = Image.new("L", (PROBE_SIZE + 8, PROBE_SIZE + 8), 255)
    ImageDraw.Draw(img).text((4, 2), ch, font=font, fill=0)
    data = img.tobytes()
    return sum(1 for p in data if p < 128), data


def build_cells(rng: random.Random) -> dict[str, list[str]]:
    font = ImageFont.truetype(FONT_PATH, PROBE_SIZE)
    _, tofu = glyph_ink(font, "�")

    corpus = "".join(load_passages("data/corpus.txt"))
    freq = Counter(c for c in corpus if "一" <= c <= "鿿")
    common_chars = {c for c, n in freq.items() if n >= MIN_FREQ}

    def measure(chars) -> list[tuple[int, str]]:
        out, seen = [], set()
        for ch in chars:
            ink, fp = glyph_ink(font, ch)
            if ink < 20 or fp == tofu or fp in seen:
                continue                      # 空白、豆腐块、或与已收字渲染相同
            seen.add(fp)
            out.append((ink, ch))
        return out

    common = measure(sorted(common_chars))
    rare_pool = [chr(c) for lo, hi in RARE_SCAN for c in range(lo, hi)
                 if chr(c) not in freq]
    rng.shuffle(rare_pool)
    rare = measure(rare_pool[:3000])

    # 取两组墨点范围的交集，避免「生僻组普遍更复杂」成为新的混淆
    lo = max(min(i for i, _ in common), min(i for i, _ in rare))
    hi = min(max(i for i, _ in common), max(i for i, _ in rare))
    common = [(i, c) for i, c in common if lo <= i <= hi]
    rare = [(i, c) for i, c in rare if lo <= i <= hi]
    cut = median([i for i, _ in common + rare])
    print(f"墨点交集区间 [{lo}, {hi}]，中位数 {cut:.0f}")

    cells = {
        "常用_简单": [c for i, c in common if i <= cut],
        "常用_复杂": [c for i, c in common if i > cut],
        "生僻_简单": [c for i, c in rare if i <= cut],
        "生僻_复杂": [c for i, c in rare if i > cut],
    }
    for name, chars in cells.items():
        print(f"  {name}: {len(chars)} 字")
    assert all(len(v) >= 50 for v in cells.values()), "某格候选字不足 50，无法取样"
    return cells


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH, _attn_implementation="eager",
        trust_remote_code=True, use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    rng = random.Random(SEED)
    cells = build_cells(rng)
    tokenizer, model = load_model()

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for cell_name, pool in cells.items():
            for trial in range(N_TRIALS):
                text = "".join(rng.choice(pool) for _ in range(N_CHARS))
                for font_size in FONT_SIZES:
                    cfg = RenderConfig(canvas_size=CANVAS, font_path=FONT_PATH,
                                       font_size=font_size)
                    rendered = render_text(text, cfg)
                    if rendered.chars_rendered < len(text):
                        continue
                    with tempfile.TemporaryDirectory() as tmp:
                        img = str(Path(tmp) / "p.png")
                        rendered.image.save(img)
                        out = model.infer(
                            tokenizer, prompt="<image>\nFree OCR. ",
                            image_file=img, output_path=tmp,
                            base_size=CANVAS, image_size=CANVAS, crop_mode=False,
                            test_compress=True, save_results=False, eval_mode=True,
                        )
                    if out is None:
                        raise RuntimeError("模型未返回文本，检查 eval_mode 是否为 True")
                    freq_lvl, cx_lvl = cell_name.split("_")
                    rec = {
                        "cell": cell_name, "frequency": freq_lvl, "complexity": cx_lvl,
                        "trial": trial, "font_size": font_size,
                        "cer": char_error_rate(text, " ".join(str(out).split())),
                        "length_ratio": length_ratio(text, " ".join(str(out).split())),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{cell_name:<10} t{trial} S={font_size:>2} CER={rec['cer']:.3f}")


if __name__ == "__main__":
    main()
