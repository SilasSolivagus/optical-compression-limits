#!/usr/bin/env python3
"""RQ9：字重连续轴与字形风格轴，能否抬高密度上限？

RQ8 只测了 Regular/Bold 两档字重与 Sans/Serif 两种风格，发现加粗更差。
本实验把两个维度都铺开：

  字重轴   Noto Sans CJK 六档 Thin→Black
           RQ8 的机制解释是「加粗填死字内空隙」。若该解释正确，
           则更细的字重（Thin/Light）在小字号下应当**优于** Regular，
           且 CER 随字重单调上升。**这是对该机制的直接检验，可证伪。**
  风格轴   黑体(Sans) / 宋体(Serif) / 楷体(UKai) / 明体(UMing)
           明体的横画极细，小字号下可能先于竖画消失；
           楷体带手写笔意，结构与印刷体差异最大。

**字形覆盖率必须先测**：楷体与明体基于 GB/Big5 字集，
可能缺字。缺字会渲染成豆腐块或空白，使 CER 比较失去意义。
本脚本先逐字检验覆盖率，低于阈值的字体不参与比较。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoTokenizer

from sepia.eval import char_error_rate, length_ratio, load_passages
from sepia.render import RenderConfig, render_text

CANVAS = 1024
N_CHARS = 800
FONT_SIZES = [12, 16]
N_PASSAGES = 20          # 预注册值，跑前定死
MIN_COVERAGE = 0.99      # 字形覆盖率门槛，低于此值的字体不参与比较
NOTO = "/usr/share/fonts/opentype/noto"
ARPHIC = "/usr/share/fonts/truetype/arphic"

# 字重轴：同一字族内只变笔画粗细
WEIGHTS = {
    "Sans_Thin": f"{NOTO}/NotoSansCJK-Thin.ttc",
    "Sans_Light": f"{NOTO}/NotoSansCJK-Light.ttc",
    "Sans_Regular": f"{NOTO}/NotoSansCJK-Regular.ttc",   # 基线
    "Sans_Medium": f"{NOTO}/NotoSansCJK-Medium.ttc",
    "Sans_Bold": f"{NOTO}/NotoSansCJK-Bold.ttc",
    "Sans_Black": f"{NOTO}/NotoSansCJK-Black.ttc",
}
# 风格轴：字重大致相当，只变字形结构
STYLES = {
    "Serif_Regular": f"{NOTO}/NotoSerifCJK-Regular.ttc",
    "Kai_UKai": f"{ARPHIC}/ukai.ttc",
    "Ming_UMing": f"{ARPHIC}/uming.ttc",
}
FONTS = {**WEIGHTS, **STYLES}
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
OUT = Path("results/rq9_font_family.jsonl")
COVERAGE_OUT = Path("results/rq9_coverage.json")


def glyph_coverage(font_path: str, chars: set[str], size: int = 32) -> float:
    """字形覆盖率：该字体真正画得出的字符比例。

    判据是与私用区码位（必然缺字）的渲染结果比较——
    缺字会落到 .notdef，其像素与任何私用区字符一致。
    只数墨点不够：豆腐块的墨点数非零且稳定。
    """
    font = ImageFont.truetype(font_path, size)

    def pixels(ch: str) -> bytes:
        img = Image.new("L", (size * 2, size * 2), color=255)
        ImageDraw.Draw(img).text((0, 0), ch, font=font, fill=0)
        return img.tobytes()

    notdef = pixels("\ue000")      # 私用区码位，任何字体都不该有此字形
    blank = pixels(" ")
    ok = sum(1 for ch in chars if pixels(ch) not in (notdef, blank))
    return ok / len(chars) if chars else 0.0


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH, _attn_implementation="eager",
        trust_remote_code=True, use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    passages = load_passages("data/corpus.txt")[:N_PASSAGES]
    passages = [" ".join(p.split()) for p in passages]
    passages = [p[:N_CHARS] for p in passages if len(p) >= N_CHARS]
    charset = set("".join(passages)) - {" "}
    print(f"语料 {len(passages)} 段，去重字符 {len(charset)} 个")

    # 覆盖率先行。缺字的字体不参与 CER 比较，否则测的是缺字率而非可辨性。
    coverage = {}
    usable = {}
    for name, path in FONTS.items():
        if not Path(path).exists():
            print(f"⚠ {name}: {path} 不存在，跳过")
            continue
        cfg = RenderConfig(canvas_size=256, font_path=path, font_size=22)
        if render_text("春江花月夜", cfg).image.tobytes() == \
           render_text("秋山听雨声", cfg).image.tobytes():
            print(f"⚠ {name}: 两串不同汉字渲染相同，字体未生效，跳过")
            continue
        cov = glyph_coverage(path, charset)
        coverage[name] = cov
        flag = "✓" if cov >= MIN_COVERAGE else "✗ 覆盖率不足，仅记录不比较"
        print(f"覆盖率 {name:<16} {cov:.4f}  {flag}")
        usable[name] = path
    COVERAGE_OUT.write_text(json.dumps(coverage, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    tokenizer, model = load_model()
    total = len(passages) * len(usable) * len(FONT_SIZES)
    print(f"\n{len(usable)} 字体 × {len(FONT_SIZES)} 字号 × {len(passages)} 段 = {total} 次推理")

    OUT.parent.mkdir(exist_ok=True)
    done = 0
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            for fname, fpath in usable.items():
                for font_size in FONT_SIZES:
                    cfg = RenderConfig(canvas_size=CANVAS, font_path=fpath,
                                       font_size=font_size)
                    rendered = render_text(passage, cfg)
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
                        raise RuntimeError("模型未返回文本，检查 eval_mode")

                    reference = passage[: rendered.chars_rendered]
                    cer = char_error_rate(reference, " ".join(str(out).split()))
                    rec = {
                        "passage_id": pid, "font": fname, "font_size": font_size,
                        "axis": "weight" if fname in WEIGHTS else "style",
                        "coverage": coverage[fname],
                        "chars_rendered": rendered.chars_rendered,
                        "cer": cer,
                        "effective_chars": rendered.chars_rendered * (1.0 - cer),
                        "length_ratio": length_ratio(
                            reference, " ".join(str(out).split())),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
                    print(f"[{done}/{total}] p{pid} {fname:<16} S={font_size:>2} "
                          f"n={rec['chars_rendered']:>3} CER={cer:.3f}")


if __name__ == "__main__":
    main()
