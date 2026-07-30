#!/usr/bin/env python3
"""RQ5：字形复杂度是否限制了字符集的可用规模？

若「用生僻字当符号、扩大字母表以提高密度」这个构想成立，
前提是复杂字形与简单字形一样容易被识别。exp0 已证明瓶颈是字形分辨率，
因此这个前提很可疑——生僻字笔画多，可能需要更大字号。

设计：按视觉复杂度分层，各层构造等长随机串，同字号渲染后比较 CER。
复杂度以固定参考字号下的墨点像素数度量，直接反映字形占用的视觉信息量。

前置检查：所选字符必须在字体中真有字形。字体缺字会渲染成豆腐块，
届时测的是缺字率而非复杂度。逐字验证「两个不同字符渲染出不同像素」。

判据见 docs/研究方案.md，实验前已写定：
  复杂组 - 简单组 >= 0.10 且显著  → 生僻字编码方向被否定
  < 0.05 或不显著                 → 该方向值得继续探索
"""
from __future__ import annotations

import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoTokenizer

from sepia import SEED
from sepia.eval import char_error_rate, length_ratio
from sepia.render import RenderConfig, render_text

CANVAS = 1024
N_CHARS = 800
FONT_SIZES = [12, 16, 22]
N_TRIALS = 8                 # 每层每字号重复次数（不同随机串）
PROBE_SIZE = 48              # 度量复杂度时的参考字号
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
FONT_PATH = os.environ["SEPIA_FONT_PATH"]
OUT = Path("results/rq5_glyph_complexity.jsonl")

# 候选字符来源：基本区（常用，多为简单）+ 扩展区（生僻，多为复杂）
CANDIDATE_RANGES = [
    (0x4E00, 0x4E00 + 2000),     # CJK 基本区开头，含大量常用简单字
    (0x6000, 0x6000 + 2000),     # 基本区中段
    (0x9000, 0x9000 + 1400),     # 基本区末段，生僻字比例升高
]


def glyph_ink(font: ImageFont.FreeTypeFont, ch: str) -> tuple[int, bytes]:
    """返回该字形的墨点数与像素指纹。指纹用于检测豆腐块。"""
    img = Image.new("L", (PROBE_SIZE + 8, PROBE_SIZE + 8), 255)
    ImageDraw.Draw(img).text((4, 2), ch, font=font, fill=0)
    data = img.tobytes()
    return sum(1 for p in data if p < 128), data


def build_tiers() -> dict[str, list[str]]:
    """按墨点数把字符分成三层，并剔除字体缺字（豆腐块）。"""
    font = ImageFont.truetype(FONT_PATH, PROBE_SIZE)
    # 先取一个已知存在的字形做豆腐块参照
    _, tofu_ref = glyph_ink(font, "�")

    measured: list[tuple[int, str]] = []
    seen_fingerprints: dict[bytes, str] = {}
    for lo, hi in CANDIDATE_RANGES:
        for cp in range(lo, hi):
            ch = chr(cp)
            ink, fp = glyph_ink(font, ch)
            if ink < 20:                      # 空白或近乎空白，字体无此字形
                continue
            if fp == tofu_ref:                # 与替换符渲染相同，判为缺字
                continue
            if fp in seen_fingerprints:       # 与已收字符渲染完全相同，判为缺字
                continue
            seen_fingerprints[fp] = ch
            measured.append((ink, ch))

    measured.sort()
    n = len(measured)
    third = n // 3
    tiers = {
        "简单": [c for _, c in measured[:third]],
        "中等": [c for _, c in measured[third:2 * third]],
        "复杂": [c for _, c in measured[2 * third:]],
    }
    print(f"可用字形 {n} 个（已剔除缺字与重复渲染）")
    for name, chars in tiers.items():
        inks = [i for i, c in measured if c in set(chars)]
        print(f"  {name}: {len(chars)} 字，墨点 {min(inks)}~{max(inks)}")
    return tiers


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
    tiers = build_tiers()
    tokenizer, model = load_model()

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for tier_name, pool in tiers.items():
            for trial in range(N_TRIALS):
                text = "".join(rng.choice(pool) for _ in range(N_CHARS))
                for font_size in FONT_SIZES:
                    cfg = RenderConfig(
                        canvas_size=CANVAS, font_path=FONT_PATH, font_size=font_size
                    )
                    rendered = render_text(text, cfg)
                    if rendered.chars_rendered < len(text):
                        print(f"{tier_name} t{trial} S={font_size} 溢出，跳过")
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
                    reference = text[: rendered.chars_rendered]
                    hypothesis = " ".join(str(out).split())
                    rec = {
                        "tier": tier_name, "trial": trial, "font_size": font_size,
                        "chars_rendered": rendered.chars_rendered,
                        "cer": char_error_rate(reference, hypothesis),
                        "length_ratio": length_ratio(reference, hypothesis),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{tier_name} t{trial} S={font_size:>2} CER={rec['cer']:.3f}")


if __name__ == "__main__":
    main()
