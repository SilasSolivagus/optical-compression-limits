#!/usr/bin/env python3
"""RQ10：字体之外的排版维度，能否抬高密度上限？

RQ8/RQ9 已封死字体与字重。本实验补上剩下的排版自由度，
使「排版优化空间有限」这一说法有完整的证据覆盖，而不再只是推测。

**单因素设计**：每次只改一个维度，其余固定为基线，
故任何差异都可直接归因于被改动的那一项。基线即此前全部实验所用的配置。

  基线      行距 1.2、边距 16、单栏、prompt "Free OCR. "
  行距      1.0 / 1.5 / 2.0    —— 行距大则行间干扰小，但装得少
  边距      0 / 48             —— 边距小则装得多，但可能触及视觉编码器的边界效应
  分栏      2 栏               —— 短行是否更易跟读
  prompt    markdown / 朴素指令 —— 提示词是否改变解码行为

**关键指标是 effective_chars 而非 CER**：这些维度多数是在
「装得多」与「认得准」之间做交换。只看 CER 会把「装得少所以认得准」
误判为改进。effective_chars = chars_rendered × (1 - CER) 才是净效果。

样本量运行前定死为 20 段，不追加。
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

CANVAS = 1024
N_CHARS = 3000           # 足以在小字号下溢出，使「装得多」这一维度真正生效
FONT_SIZES = [12, 16]
N_PASSAGES = 20          # 预注册值，跑前定死
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
PROMPT_BASE = "<image>\nFree OCR. "

# (名称, 渲染参数覆盖, prompt)
CONFIGS = [
    ("baseline",      {},                          PROMPT_BASE),
    ("line_1.0",      {"line_spacing": 1.0},       PROMPT_BASE),
    ("line_1.5",      {"line_spacing": 1.5},       PROMPT_BASE),
    ("line_2.0",      {"line_spacing": 2.0},       PROMPT_BASE),
    ("margin_0",      {"margin": 0},               PROMPT_BASE),
    ("margin_48",     {"margin": 48},              PROMPT_BASE),
    ("columns_2",     {"columns": 2},              PROMPT_BASE),
    ("prompt_md",     {}, "<image>\n<|grounding|>Convert the document to markdown. "),
    ("prompt_plain",  {}, "<image>\nRead all the text in the image. "),
]
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
OUT = Path("results/rq10_layout.jsonl")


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
    passages = [p[:N_CHARS] for p in passages if len(p) >= 1800]
    total = len(passages) * len(CONFIGS) * len(FONT_SIZES)
    print(f"{len(passages)} 段 × {len(CONFIGS)} 配置 × {len(FONT_SIZES)} 字号 "
          f"= {total} 次推理")

    OUT.parent.mkdir(exist_ok=True)
    done = 0
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            for cname, overrides, prompt in CONFIGS:
                for font_size in FONT_SIZES:
                    cfg = RenderConfig(canvas_size=CANVAS, font_path=FONT_PATH,
                                       font_size=font_size, **overrides)
                    rendered = render_text(passage, cfg)
                    with tempfile.TemporaryDirectory() as tmp:
                        img = str(Path(tmp) / "p.png")
                        rendered.image.save(img)
                        out = model.infer(
                            tokenizer, prompt=prompt, image_file=img,
                            output_path=tmp,
                            base_size=CANVAS, image_size=CANVAS, crop_mode=False,
                            test_compress=True, save_results=False, eval_mode=True,
                        )
                    if out is None:
                        raise RuntimeError("模型未返回文本，检查 eval_mode")

                    # 分栏时渲染顺序为「先填满左栏再填右栏」，
                    # 故参考文本仍是原文前缀，与单栏一致。
                    reference = passage[: rendered.chars_rendered]
                    cer = char_error_rate(reference, " ".join(str(out).split()))
                    rec = {
                        "passage_id": pid, "config": cname,
                        "font_size": font_size,
                        "chars_rendered": rendered.chars_rendered,
                        "cer": cer,
                        "effective_chars": rendered.chars_rendered * (1.0 - cer),
                        "length_ratio": length_ratio(
                            reference, " ".join(str(out).split())),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
                    print(f"[{done}/{total}] p{pid} {cname:<14} S={font_size:>2} "
                          f"n={rec['chars_rendered']:>4} CER={cer:.3f} "
                          f"eff={rec['effective_chars']:.0f}")


if __name__ == "__main__":
    main()
