#!/usr/bin/env python3
"""RQ6：为什么更高的分辨率档位反而更差？

V1 观察到反常：400 视觉 token 档位（1280 画布）的问答准确率
显著低于 256 档位（1024 画布），尽管前者装下了全部内容、压缩比更低。

该观察中两个因素纠缠在一起：
  · 档位不同（1024 vs 1280）
  · 实际渲染的内容量不同（1024 会溢出丢尾，1280 不会）

本实验用**完全相同的文本**跑不同档位，把档位效应单独分离出来。

两个条件：
  短文本 L=600   四个档位都装得下，可看完整的档位趋势
  长文本 L=2000  仅 1024 与 1280 装得下，正对 V1 的反常区间

H6：档位本身影响识别准确率，且 1280 档位劣于 1024 档位。
判据：同一文本下，1280 的 CER 显著高于 1024（差值 >= 0.05 且 t >= 2）
      → 反常源于档位本身，而非内容量
      否则 → 反常源于内容量差异，档位无独立效应
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from sepia.eval import char_error_rate, length_ratio, load_passages
from sepia.render import RenderConfig, render_text

# 档位 -> (画布, 视觉token)
TIERS = [(512, 64), (640, 100), (1024, 256), (1280, 400)]
LENGTHS = [600, 2000]
FONT_SIZE = 16
N_PASSAGES = 20         # 首轮 8 段导致每格 n=8，两个关键对比均不显著
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
FONT_PATH = os.environ["SEPIA_FONT_PATH"]
OUT = Path("results/rq6_tier_anomaly.jsonl")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH, _attn_implementation="eager",
        trust_remote_code=True, use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    tokenizer, model = load_model()
    passages = load_passages("data/corpus.txt")[:N_PASSAGES]
    passages = [" ".join(p.split()) for p in passages]

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            for length in LENGTHS:
                if len(passage) < length:
                    continue
                text = passage[:length]
                for canvas, vtokens in TIERS:
                    cfg = RenderConfig(
                        canvas_size=canvas, font_path=FONT_PATH, font_size=FONT_SIZE
                    )
                    rendered = render_text(text, cfg)
                    # 只保留完整装下的组合，否则内容量又不受控了
                    if rendered.chars_rendered < len(text):
                        continue
                    with tempfile.TemporaryDirectory() as tmp:
                        img = str(Path(tmp) / "p.png")
                        rendered.image.save(img)
                        out = model.infer(
                            tokenizer, prompt="<image>\nFree OCR. ",
                            image_file=img, output_path=tmp,
                            base_size=canvas, image_size=canvas, crop_mode=False,
                            test_compress=True, save_results=False, eval_mode=True,
                        )
                    if out is None:
                        raise RuntimeError("模型未返回文本，检查 eval_mode 是否为 True")
                    hypothesis = " ".join(str(out).split())
                    # 画布占用率：同样的文本在大画布上更稀疏，这本身可能是原因之一
                    fill = length / (canvas * canvas / (FONT_SIZE * FONT_SIZE * 1.2))
                    rec = {
                        "passage_id": pid, "length": length,
                        "canvas": canvas, "vision_tokens": vtokens,
                        "fill_ratio": round(fill, 3),
                        "cer": char_error_rate(text, hypothesis),
                        "length_ratio": length_ratio(text, hypothesis),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"p{pid} L={length:>4} 画布{canvas:>4} "
                          f"占用{fill:.2f} CER={rec['cer']:.3f}")


if __name__ == "__main__":
    main()
