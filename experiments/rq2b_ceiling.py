#!/usr/bin/env python3
"""RQ2b：信息送达的天花板是字形可辨性，还是编码器容量？

**本实验直接质疑本研究的头条结论。** 判据刻意设成不利于原结论：
只要英文的送达比特能随字号继续上升，原结论即保住；上升不动才判为容量天花板。

修 RQ2 的两处缺陷：
  一  英文 B 臂字号 12 下画布未填满（文本上限 9000 太短），该格无效
  二  样本窗口重叠严重（中文约 76%），样本远不独立

改用长文本流语料，窗口按最小字号的画布容量设定，样本间尽量不重叠。

**跑前写定的排除规则**：解码器 max_position_embeddings = 8192，
字号足够小时画布装的文本会超出解码器能输出的长度，此时约束是解码器而非图像。
mean(length_ratio) < 0.75 的格判为「解码器受限」，不参与天花板比较。
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import zlib
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from sepia.eval import char_error_rate, length_ratio
from sepia.render import RenderConfig, render_text

CANVAS = 1024
N_SAMPLES = 20           # 预注册值，跑前定死
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

# 窗口长度按各语言最小字号的画布容量设定，确保溢出（即画布填满）
PLANS = {
    "en": {"corpus": "data/corpus_long_en.txt", "window": 45000,
           "sizes": [7, 9, 12, 16, 22]},
    "zh": {"corpus": "data/corpus_long_zh.txt", "window": 20000,
           "sizes": [9, 12, 16, 22]},
}
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
OUT = Path("results/rq2b_ceiling.jsonl")
INFO_OUT = Path("results/rq2b_info_density.json")


def bits_per_char(text: str) -> dict[str, float]:
    """每字符信息量的两种估计，均由文本自身算出。

    两者偏向相反，真值被夹在中间（RQ2 已实证）：
      zlib     按字节压缩，中文 UTF-8 每字 3 字节，故高估中文
      unigram  忽略上下文冗余，英文序列冗余远大于中文，故高估英文
    """
    counts = Counter(text)
    n = len(text)
    unigram = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return {"unigram_entropy": unigram,
            "zlib_bits": len(zlib.compress(text.encode("utf-8"), 9)) * 8 / n}


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH, _attn_implementation="eager",
        trust_remote_code=True, use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    info, samples = {}, {}
    for lang, plan in PLANS.items():
        stream = " ".join(Path(plan["corpus"]).read_text(encoding="utf-8").split())
        info[lang] = bits_per_char(stream)
        w = plan["window"]
        step = max(1, (len(stream) - w) // N_SAMPLES)
        samples[lang] = [stream[i * step: i * step + w] for i in range(N_SAMPLES)]
        overlap = max(0.0, 1 - step / w)
        print(f"{lang}: 流 {len(stream)} 字符，窗口 {w}，步长 {step}，"
              f"重叠 {overlap:.0%}，"
              f"zlib {info[lang]['zlib_bits']:.2f} bit/字符")
    INFO_OUT.parent.mkdir(exist_ok=True)
    INFO_OUT.write_text(json.dumps(info, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    # 断点续跑（远端曾因欠费被掐断）
    finished: set[tuple] = set()
    if OUT.exists():
        kept = []
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            finished.add((r["lang"], r["sample_id"], r["font_size"]))
            kept.append(line)
        OUT.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        print(f"续跑：已有 {len(finished)} 条，跳过")

    tokenizer, model = load_model()
    total = sum(len(p["sizes"]) for p in PLANS.values()) * N_SAMPLES
    print(f"共 {total} 次推理，待跑 {total - len(finished)} 次")

    done = len(finished)
    with OUT.open("a", encoding="utf-8") as f:
        for lang, plan in PLANS.items():
            for sid, text in enumerate(samples[lang]):
                for font_size in plan["sizes"]:
                    if (lang, sid, font_size) in finished:
                        continue
                    cfg = RenderConfig(canvas_size=CANVAS, font_path=FONT_PATH,
                                       font_size=font_size)
                    rendered = render_text(text, cfg)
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

                    reference = text[: rendered.chars_rendered]
                    hyp = " ".join(str(out).split())
                    cer = char_error_rate(reference, hyp)
                    delivered = rendered.chars_rendered * (1.0 - cer)
                    rec = {
                        "lang": lang, "sample_id": sid, "font_size": font_size,
                        "chars_rendered": rendered.chars_rendered,
                        "overflowed": rendered.chars_rendered < len(text),
                        "cer": cer,
                        "delivered_chars": delivered,
                        "delivered_bits_zlib": delivered * info[lang]["zlib_bits"],
                        "delivered_bits_unigram":
                            delivered * info[lang]["unigram_entropy"],
                        "length_ratio": length_ratio(reference, hyp),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
                    print(f"[{done}/{total}] {lang} s{sid} S={font_size:>2} "
                          f"n={rec['chars_rendered']:>5} CER={cer:.3f} "
                          f"lr={rec['length_ratio']:.2f} "
                          f"bits={rec['delivered_bits_zlib']:.0f}")


if __name__ == "__main__":
    main()
