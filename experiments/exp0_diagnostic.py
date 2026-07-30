#!/usr/bin/env python3
"""诊断实验：识别错误的瓶颈是"看不清"还是"装不下"。

这一步决定后续所有工作的方向，成本远低于其他实验，因此排在最前。

问题：压缩比升高时准确率下降，原因有二，对策完全相反——
  ① 分辨率限制：字太小、笔画糊，编码器认不出   → 优化字形与排版有效
  ② 容量限制：字很清楚，但编码器压缩时丢信息   → 排版怎么调都无效

设计：二维扫描，把两个变量分开。
  变量 N  渲染进画布的字符数 —— 信息量
  变量 S  字号             —— 清晰度
  画布固定 1024×1024（对应 256 个视觉 token）

判读：
  准确率主要随 N 变化而对 S 不敏感  → 容量限制（假设 ②）
  准确率主要随 S 变化              → 分辨率限制（假设 ①）

注意：字号大 + 字符多的组合会溢出画布，此时实际渲染字数少于 N，
信息量不再受控。这类组合单独标记并排除出主分析。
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

CANVAS = 1024                      # 固定画布 = 固定 256 视觉 token

# 网格按真机实测标定：1024² 画布、字号 20 时装得下约 396 字。
# 容量近似随字号平方反比，据此推算各字号容量：
#   S=7 约 3200 / S=9 约 1950 / S=12 约 1100 / S=16 约 620 / S=22 约 330
# 因此每个 N 都有若干字号装得下，形成可比较的阶梯；
# 小字号是达到 10× 压缩的必要条件（字号 20 时压缩比仅 1.29，几乎没压缩）。
CHAR_COUNTS = [200, 400, 800, 1600, 3000]
FONT_SIZES = [7, 9, 12, 16, 22]
N_PASSAGES = 5
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
FONT_PATH = os.environ["SEPIA_FONT_PATH"]
OUT = Path("results/exp0_diagnostic.jsonl")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        # 必须是 eager：该架构不支持 sdpa（transformers 会直接报错），
        # 而 flash_attention_2 的 wheel 在本环境装不上。本实验量级下速度差异可接受。
        _attn_implementation="eager",
        trust_remote_code=True,
        use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    tokenizer, model = load_model()
    passages = load_passages("data/corpus.txt")[:N_PASSAGES]
    print(f"语料 {len(passages)} 段，组合 {len(CHAR_COUNTS)}×{len(FONT_SIZES)}")

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            # 渲染器把任意空白折叠成一次断行机会，所以 chars_rendered 的下标
            # 是相对「折叠后」的文本而言。参考文本必须同样归一化，
            # 否则切片与原文错位，版式差异会被当成识别错误计入 CER。
            passage = " ".join(passage.split())
            for n_chars in CHAR_COUNTS:
                if len(passage) < n_chars:
                    continue                      # 该段不够长，跳过
                source = passage[:n_chars]
                for font_size in FONT_SIZES:
                    cfg = RenderConfig(
                        canvas_size=CANVAS, font_path=FONT_PATH, font_size=font_size
                    )
                    rendered = render_text(source, cfg)
                    overflowed = rendered.chars_rendered < len(source)

                    # 溢出组合的信息量不受控，本来就要排除出主分析。
                    # 渲染很便宜（CPU），推理很贵（约 10s），所以只记容量、不做推理。
                    if overflowed:
                        f.write(json.dumps({
                            "passage_id": pid, "n_chars": n_chars, "font_size": font_size,
                            "chars_rendered": rendered.chars_rendered,
                            "overflowed": True, "cer": None, "length_ratio": None,
                        }, ensure_ascii=False) + "\n")
                        f.flush()
                        print(f"p{pid} N={n_chars:>4} S={font_size:>2} "
                              f"容量{rendered.chars_rendered:>4}字 [溢出，跳过推理]")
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
                            eval_mode=True,
                        )

                    # infer 不传 eval_mode=True 会返回 None 并只把文本打到 stdout。
                    # 若放任 str(None) 进入指标，CER 会恒为 1.0 而全程不报错。
                    if out is None:
                        raise RuntimeError("模型未返回文本，检查 eval_mode 是否为 True")

                    # 只对真正画上去的那部分算保真度。
                    # 识别结果同样归一化：我们衡量的是内容存活率，不是版式还原度，
                    # 不归一化的话模型自己的换行会被整段计为错误。
                    reference = source[: rendered.chars_rendered]
                    hypothesis = " ".join(str(out).split())
                    rec = {
                        "passage_id": pid,
                        "n_chars": n_chars,
                        "font_size": font_size,
                        "chars_rendered": rendered.chars_rendered,
                        "overflowed": overflowed,     # 溢出则信息量不受控，排除出主分析
                        "cer": char_error_rate(reference, hypothesis),
                        "length_ratio": length_ratio(reference, hypothesis),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    mark = " [溢出]" if overflowed else ""
                    print(
                        f"p{pid} N={n_chars:>4} S={font_size:>2} "
                        f"渲染{rendered.chars_rendered:>4}字 CER={rec['cer']:.3f}{mark}"
                    )


if __name__ == "__main__":
    main()
