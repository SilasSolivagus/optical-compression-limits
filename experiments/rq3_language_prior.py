#!/usr/bin/env python3
"""RQ3：解码器的准确率有多少来自语言先验，而非视觉识别？

本研究的枢纽。若解码器主要靠语言先验补全模糊字形，
则任何非语言的编码方案（如用生僻字承载任意数据）都不成立。

三组对照，字符集、字符数、字号、画布完全相同，仅语言结构不同：
  A 原文              保留全部结构
  B 三字切块后打乱     保留局部字形组合，破坏句法与语义
  C 字符池随机重排     保留字频分布，破坏一切结构

字频在三组间严格一致，因此字形辨认难度受控——
三组之间的差异只能来自语言结构。

判据（见 docs/研究方案.md，跑前已写定）：
  C - A <= 0.05          语言先验可忽略 → 编码路线可行
  C - A >= 0.20          语言先验主导   → 编码路线不成立
  介于两者之间           部分依赖       → 按差值折算可用密度上限
"""
from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from sepia import SEED
from sepia.eval import char_error_rate, length_ratio, load_passages
from sepia.render import RenderConfig, render_text

CANVAS = 1024
N_CHARS = 800          # 约 4× 压缩，位于已知可用区间内
FONT_SIZES = [12, 16, 22]
N_PASSAGES = 20          # 首轮 10 段导致 n=21~30，统计不显著，补至全部语料
CHUNK = 3              # B 组的切块粒度
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
FONT_PATH = os.environ["SEPIA_FONT_PATH"]
OUT = Path("results/rq3_language_prior.jsonl")


def make_groups(text: str, rng: random.Random) -> dict[str, str]:
    """构造三组。B 与 C 的字符多重集与 A 完全相同，只是顺序不同。"""
    chars = list(text)

    chunks = [text[i:i + CHUNK] for i in range(0, len(text), CHUNK)]
    rng.shuffle(chunks)
    shuffled_chunks = "".join(chunks)

    pool = chars[:]
    rng.shuffle(pool)
    shuffled_chars = "".join(pool)

    assert sorted(shuffled_chunks) == sorted(text), "B 组字符集与 A 不一致"
    assert sorted(shuffled_chars) == sorted(text), "C 组字符集与 A 不一致"
    return {"A_原文": text, "B_块打乱": shuffled_chunks, "C_全随机": shuffled_chars}


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        # 该架构不支持 sdpa；flash-attn 在本环境不可用
        _attn_implementation="eager",
        trust_remote_code=True,
        use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    rng = random.Random(SEED)
    tokenizer, model = load_model()

    passages = load_passages("data/corpus.txt")[:N_PASSAGES]
    passages = [" ".join(p.split()) for p in passages]      # 与渲染器的空白折叠对齐
    passages = [p[:N_CHARS] for p in passages if len(p) >= N_CHARS]
    print(f"语料 {len(passages)} 段 × 3 组 × {len(FONT_SIZES)} 字号 "
          f"= {len(passages) * 3 * len(FONT_SIZES)} 次推理")

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            groups = make_groups(passage, rng)
            for gname, gtext in groups.items():
                for font_size in FONT_SIZES:
                    cfg = RenderConfig(
                        canvas_size=CANVAS, font_path=FONT_PATH, font_size=font_size
                    )
                    rendered = render_text(gtext, cfg)
                    if rendered.chars_rendered < len(gtext):
                        print(f"p{pid} {gname} S={font_size} 溢出，跳过")
                        continue

                    with tempfile.TemporaryDirectory() as tmp:
                        img = str(Path(tmp) / "p.png")
                        rendered.image.save(img)
                        out = model.infer(
                            tokenizer,
                            prompt="<image>\nFree OCR. ",
                            image_file=img,
                            output_path=tmp,
                            base_size=CANVAS, image_size=CANVAS, crop_mode=False,
                            test_compress=True, save_results=False,
                            eval_mode=True,     # 不传则返回 None，只向 stdout 打印
                        )
                    if out is None:
                        raise RuntimeError("模型未返回文本，检查 eval_mode 是否为 True")

                    reference = gtext[: rendered.chars_rendered]
                    hypothesis = " ".join(str(out).split())
                    rec = {
                        "passage_id": pid,
                        "group": gname,
                        "font_size": font_size,
                        "chars_rendered": rendered.chars_rendered,
                        "cer": char_error_rate(reference, hypothesis),
                        "length_ratio": length_ratio(reference, hypothesis),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"p{pid} {gname:<10} S={font_size:>2} CER={rec['cer']:.3f}")


if __name__ == "__main__":
    main()
