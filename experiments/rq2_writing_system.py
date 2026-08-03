#!/usr/bin/env python3
"""RQ2：书写系统如何影响每张画布能送达的信息量？

预注册要点（docs/研究方案.md）：**控制变量是比特信息量，不是字符数。**
汉字与拉丁字母的每字符信息量差着数倍，只比 CER 会得出错误结论——
拉丁字母字形简单、区分度高，CER 必然更低，但每个字符携带的信息也少得多。

两条臂，回答两个不同的问题：

  A 等字符数（各 800 字符）
    问：同样多的字符，哪种书写系统认得更准？
    与 RQ3/RQ8/RQ9 口径一致，可横向对照。

  B 画布填满
    问：**一张图到底能送达多少比特？** 这才是压缩场景真正关心的量。
    给足够长的文本让画布装满，测实际容量 × 准确率 × 每字符信息量。

每字符信息量用两种口径同时估计，都由语料本身算出，不依赖外部模型：
  unigram 熵    透明，但高估（忽略上下文冗余）
  zlib 比特/字符 捕捉实际冗余，作为主口径

字体固定为 Noto Sans CJK Regular——它同时覆盖汉字与拉丁字母，
用同一字体测两种语言，才能把字体因素排除掉。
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

from sepia.eval import char_error_rate, length_ratio, load_passages
from sepia.render import RenderConfig, render_text

CANVAS = 1024
FONT_SIZES = [12, 16, 22]
N_SAMPLES = 20           # 预注册值，跑前定死
ARM_A_CHARS = 800        # 等字符数臂，与 RQ3/RQ8/RQ9 一致
ARM_B_CHARS = 9000       # 填满臂：远超任何字号的容量，保证溢出
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CORPORA = {"zh": "data/corpus.txt", "en": "data/corpus_en.txt"}
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
OUT = Path("results/rq2_writing_system.jsonl")
INFO_OUT = Path("results/rq2_info_density.json")


def bits_per_char(text: str) -> dict[str, float]:
    """每字符信息量的两种估计，均由文本自身算出。"""
    counts = Counter(text)
    n = len(text)
    unigram = -sum((c / n) * math.log2(c / n) for c in counts.values())
    compressed_bits = len(zlib.compress(text.encode("utf-8"), 9)) * 8
    return {"unigram_entropy": unigram, "zlib_bits": compressed_bits / n}


def build_stream(path: str) -> str:
    """把整份语料接成一条流，供填满臂开窗取样。"""
    passages = [" ".join(p.split()) for p in load_passages(path)]
    return " ".join(passages)


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH, _attn_implementation="eager",
        trust_remote_code=True, use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    streams, samples_a, info = {}, {}, {}
    for lang, path in CORPORA.items():
        stream = build_stream(path)
        streams[lang] = stream
        info[lang] = bits_per_char(stream)
        passages = [" ".join(p.split()) for p in load_passages(path)]
        samples_a[lang] = [p[:ARM_A_CHARS] for p in passages
                           if len(p) >= ARM_A_CHARS][:N_SAMPLES]
        print(f"{lang}: 流 {len(stream)} 字符，A 臂 {len(samples_a[lang])} 段，"
              f"unigram {info[lang]['unigram_entropy']:.2f} bit/字符，"
              f"zlib {info[lang]['zlib_bits']:.2f} bit/字符")
    INFO_OUT.write_text(json.dumps(info, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    # 填满臂：等间隔开窗，窗口远长于任何字号的容量
    samples_b = {}
    for lang, stream in streams.items():
        step = max(1, (len(stream) - ARM_B_CHARS) // N_SAMPLES)
        samples_b[lang] = [stream[i * step: i * step + ARM_B_CHARS]
                           for i in range(N_SAMPLES)]

    tokenizer, model = load_model()
    jobs = [("A", lang, i, t) for lang, ts in samples_a.items()
            for i, t in enumerate(ts)]
    jobs += [("B", lang, i, t) for lang, ts in samples_b.items()
             for i, t in enumerate(ts)]
    total = len(jobs) * len(FONT_SIZES)

    # 断点续跑。远端机器曾因欠费被中途掐断，重跑全部代价过高。
    # 推理在 temperature=0 下确定性已由 RQ8/RQ9 的六格重叠精确复现验证，
    # 故续跑得到的结果与一次跑完等价。
    # 损坏行（被杀时写了半行）直接丢弃，其对应组合会被重做。
    finished: set[tuple] = set()
    if OUT.exists():
        kept = []
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                      # 半行，丢弃并重做
            finished.add((r["arm"], r["lang"], r["sample_id"], r["font_size"]))
            kept.append(line)
        OUT.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        print(f"\n续跑：已有 {len(finished)} 条完整结果，跳过")

    OUT.parent.mkdir(exist_ok=True)
    done = len(finished)
    print(f"共 {total} 次推理，待跑 {total - done} 次")

    with OUT.open("a", encoding="utf-8") as f:
        for arm, lang, sid, text in jobs:
            for font_size in FONT_SIZES:
                if (arm, lang, sid, font_size) in finished:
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
                cer = char_error_rate(reference, " ".join(str(out).split()))
                delivered = rendered.chars_rendered * (1.0 - cer)
                rec = {
                    "arm": arm, "lang": lang, "sample_id": sid,
                    "font_size": font_size,
                    "chars_rendered": rendered.chars_rendered,
                    "overflowed": rendered.chars_rendered < len(text),
                    "cer": cer,
                    "delivered_chars": delivered,
                    "delivered_bits_zlib": delivered * info[lang]["zlib_bits"],
                    "delivered_bits_unigram":
                        delivered * info[lang]["unigram_entropy"],
                    "length_ratio": length_ratio(
                        reference, " ".join(str(out).split())),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done += 1
                print(f"[{done}/{total}] {arm} {lang} s{sid} S={font_size:>2} "
                      f"n={rec['chars_rendered']:>4} CER={cer:.3f} "
                      f"bits={rec['delivered_bits_zlib']:.0f}")


if __name__ == "__main__":
    main()
