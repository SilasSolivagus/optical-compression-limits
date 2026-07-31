#!/usr/bin/env python3
"""RQ8：换字体或加粗，能不能抬高密度上限？

这是针对本研究自身结论的反例检验。核心命题是「瓶颈是字形的可辨最小尺寸」，
但全程只用过 Noto Sans CJK Regular 一种字体。粗体笔画更厚，
小字号下可能更易识别——若成立，密度上限可由排版优化抬高，核心命题须修正。

4 字体 × 3 字号 × 20 段，其余变量全部固定。
样本量在跑之前定死，不论显著与否都不追加（见 docs/研究方案.md）。

三个观察量：
  CER             字形可辨性
  chars_rendered  密度（粗体更宽，同字号装得更少）
  effective_chars = chars_rendered * (1 - CER)，每张画布真正送达的正确字数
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
N_CHARS = 800            # 与 RQ3 一致，约 4× 压缩
FONT_SIZES = [12, 16, 22]
N_PASSAGES = 20          # 预注册值，跑前定死，不得追加
FONT_DIR = "/usr/share/fonts/opentype/noto"
FONTS = {
    "Sans_Regular": f"{FONT_DIR}/NotoSansCJK-Regular.ttc",    # 基线，此前全部实验所用
    "Sans_Bold": f"{FONT_DIR}/NotoSansCJK-Bold.ttc",
    "Serif_Regular": f"{FONT_DIR}/NotoSerifCJK-Regular.ttc",
    "Serif_Bold": f"{FONT_DIR}/NotoSerifCJK-Bold.ttc",
}
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
OUT = Path("results/rq8_font_weight.jsonl")


def check_fonts() -> None:
    """字体自检。远端曾出现无 CJK 字体、中文渲染成豆腐块且不报错的情况。

    正确判据是「两串不同汉字必须渲染出不同像素」——只看墨点数不够，
    豆腐块的墨点数也是非零且稳定的。
    """
    for name, path in FONTS.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"{name}: {path} 不存在")
        cfg = RenderConfig(canvas_size=256, font_path=path, font_size=22)
        a = render_text("春江花月夜", cfg).image.tobytes()
        b = render_text("秋山听雨声", cfg).image.tobytes()
        if a == b:
            raise RuntimeError(f"{name}: 两串不同汉字渲染出相同像素，字体未生效")
        print(f"字体自检通过  {name}")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        _attn_implementation="eager",   # 该架构不支持 sdpa
        trust_remote_code=True,
        use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    check_fonts()
    tokenizer, model = load_model()

    passages = load_passages("data/corpus.txt")[:N_PASSAGES]
    passages = [" ".join(p.split()) for p in passages]     # 与渲染器的空白折叠对齐
    passages = [p[:N_CHARS] for p in passages if len(p) >= N_CHARS]
    total = len(passages) * len(FONTS) * len(FONT_SIZES)
    print(f"语料 {len(passages)} 段 × {len(FONTS)} 字体 × {len(FONT_SIZES)} 字号 "
          f"= {total} 次推理")

    OUT.parent.mkdir(exist_ok=True)
    done = 0
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            for fname, fpath in FONTS.items():
                for font_size in FONT_SIZES:
                    cfg = RenderConfig(
                        canvas_size=CANVAS, font_path=fpath, font_size=font_size
                    )
                    rendered = render_text(passage, cfg)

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
                            eval_mode=True,   # 不传则返回 None，只向 stdout 打印
                        )
                    if out is None:
                        raise RuntimeError("模型未返回文本，检查 eval_mode 是否为 True")

                    # 不跳过溢出：参考文本截到实际渲染字数，故每格均有数据。
                    # 溢出量本身由 chars_rendered 记录，作为密度指标。
                    reference = passage[: rendered.chars_rendered]
                    hypothesis = " ".join(str(out).split())
                    cer = char_error_rate(reference, hypothesis)
                    rec = {
                        "passage_id": pid,
                        "font": fname,
                        "font_size": font_size,
                        "chars_rendered": rendered.chars_rendered,
                        "chars_total": rendered.chars_total,
                        "cer": cer,
                        "effective_chars": rendered.chars_rendered * (1.0 - cer),
                        "length_ratio": length_ratio(reference, hypothesis),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
                    print(f"[{done}/{total}] p{pid} {fname:<14} S={font_size:>2} "
                          f"n={rec['chars_rendered']:>3} CER={cer:.3f} "
                          f"eff={rec['effective_chars']:.0f}")


if __name__ == "__main__":
    main()
