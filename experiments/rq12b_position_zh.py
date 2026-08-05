#!/usr/bin/env python3
"""RQ12b：中文臂重跑。RQ12 首轮中文臂因语料混繁体被推入崩溃区而作废。

设计与判据与 RQ12 完全一致，只换语料（corpus_zh_stream.txt：
简体 + 精选语料的质量门槛 + 只取叙述性条目，20 个窗口重叠 0%）。
可行性探针：CER 0.238、length_ratio 1.10，已脱离崩溃区。

以下为 RQ12 原文档，设计说明同样适用：

RQ12：§3.8 的容量结论，会不会其实是位置效应？

§3.8.4 用「同字号、不同字数」论证识别容量是独立约束：
英文字号 12 下，800 字符 CER 0.0015，填满 12227 字符 CER 0.408。
**但 800 字符只占画布顶部数行，12227 字符铺满整张。**
若模型读上半部分优于下半部分，那个对照测到的就是位置而非容量。

两条互相独立的臂，检验同一件事：
  A 固定字数（800）变位置——位置是唯一变量
  B 固定位置（顶部）变字数——字数是唯一变量
**若 A 无效应而 B 有效应，容量解释被双重确认。**

判据见 docs/研究方案.md，跑前写定：
  位置间最大 CER 差 >= 0.05 且 t >= 2 → 位置效应真实，§3.8 须限定
  < 0.05                              → 位置可忽略，§3.8 成立
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from sepia.eval import char_error_rate, length_ratio
from sepia.render import RenderConfig, render_text

CANVAS = 1024
FONT_SIZE = 12           # §3.8.4 的对照就在这个字号上
MARGIN = 16
N_SAMPLES = 20           # 预注册值，跑前定死
BASE_CHARS = 800         # A 臂固定字数，与 §3.8.4 的对照一致
FILL_LEVELS = [800, 2000, 4000, 8000, None]   # None = 填满画布
POSITIONS = ["top", "middle", "bottom"]
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
# RQ12b：只重跑中文臂，改用简体 + 质量门槛的语料（见 docs/研究方案.md）
CORPORA = {"zh": "data/corpus_zh_stream.txt"}
WINDOW = 6000            # 字号 12 下中文画布约装 5100 字，6000 足以溢出
                         # 该窗口下 20 个样本互不重叠（语料 15.6 万字符）
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
OUT = Path("results/rq12b_position_zh.jsonl")


def block_height(text: str) -> int:
    """测文本块的实际墨迹高度，用于计算居中与置底的偏移量。"""
    cfg = RenderConfig(canvas_size=CANVAS, font_path=FONT_PATH,
                       font_size=FONT_SIZE, margin=MARGIN)
    img = np.array(render_text(text, cfg).image)
    rows = np.where(img.min(axis=1) < 128)[0]
    return int(rows.max() - rows.min() + 1) if len(rows) else 0


def offset_for(position: str, blk_h: int, text: str = "") -> int:
    """按位置算纵向偏移。

    **已知缺陷（首轮实验受其影响，见报告 §3.10.3）**：
    初版直接用「可用高度 − 墨迹高度」作为置底偏移。墨迹高度不含行距的
    上下留白，而渲染器的换行条件是 y + line_height <= max_y，
    故置底时最后一行装不下，系统性少渲染约一行。
    英文实测均值 698.9 字（应为 800），中文 749.3 字。

    修正：对 text 二分搜索「仍能渲染出与偏移 0 相同字数」的最大偏移量。
    该做法不依赖渲染器内部实现，故不会再被行距、边距的改动破坏。
    """
    usable = CANVAS - 2 * MARGIN
    if position == "top":
        return 0
    if not text:                                   # 兼容旧调用
        return max(0, (usable - blk_h) // 2) if position == "middle" else max(0, usable - blk_h)

    def rendered_at(off: int) -> int:
        cfg = RenderConfig(canvas_size=CANVAS, font_path=FONT_PATH,
                           font_size=FONT_SIZE, margin=MARGIN, y_offset=off)
        return render_text(text, cfg).chars_rendered

    target = rendered_at(0)
    lo, hi = 0, usable
    while lo < hi:                                 # 最大的、仍能装下 target 字的偏移
        mid = (lo + hi + 1) // 2
        if rendered_at(mid) >= target:
            lo = mid
        else:
            hi = mid - 1
    return lo if position == "bottom" else lo // 2


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH, _attn_implementation="eager",
        trust_remote_code=True, use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def run_one(model, tokenizer, text: str, y_offset: int) -> tuple[dict, int]:
    cfg = RenderConfig(canvas_size=CANVAS, font_path=FONT_PATH,
                       font_size=FONT_SIZE, margin=MARGIN, y_offset=y_offset)
    rendered = render_text(text, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        img = str(Path(tmp) / "p.png")
        rendered.image.save(img)
        out = model.infer(
            tokenizer, prompt="<image>\nFree OCR. ", image_file=img,
            output_path=tmp, base_size=CANVAS, image_size=CANVAS,
            crop_mode=False, test_compress=True, save_results=False,
            eval_mode=True,
        )
    if out is None:
        raise RuntimeError("模型未返回文本，检查 eval_mode")
    reference = text[: rendered.chars_rendered]
    hyp = " ".join(str(out).split())
    return {
        "chars_rendered": rendered.chars_rendered,
        "cer": char_error_rate(reference, hyp),
        "length_ratio": length_ratio(reference, hyp),
    }, rendered.chars_rendered


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    samples = {}
    for lang, path in CORPORA.items():
        stream = " ".join(Path(path).read_text(encoding="utf-8").split())
        step = max(1, (len(stream) - WINDOW) // N_SAMPLES)
        samples[lang] = [stream[i * step: i * step + WINDOW] for i in range(N_SAMPLES)]
        print(f"{lang}: 流 {len(stream)} 字符，{N_SAMPLES} 个 {WINDOW} 字符窗口，"
              f"重叠 {max(0.0, 1 - step / WINDOW):.0%}")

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
            finished.add((r["arm"], r["lang"], r["sample_id"], r["condition"]))
            kept.append(line)
        OUT.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        print(f"续跑：已有 {len(finished)} 条，跳过")

    tokenizer, model = load_model()
    total = N_SAMPLES * len(CORPORA) * (len(POSITIONS) + len(FILL_LEVELS))
    print(f"共 {total} 次推理，待跑 {total - len(finished)} 次")

    done = len(finished)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("a", encoding="utf-8") as f:
        for lang, texts in samples.items():
            for sid, full in enumerate(texts):
                head = full[:BASE_CHARS]
                blk_h = block_height(head)

                # A 臂：固定 800 字，只变位置
                for pos in POSITIONS:
                    key = ("A", lang, sid, pos)
                    if key in finished:
                        continue
                    off = offset_for(pos, blk_h, head)
                    rec, _ = run_one(model, tokenizer, head, off)
                    rec |= {"arm": "A", "lang": lang, "sample_id": sid,
                            "condition": pos, "y_offset": off,
                            "block_height": blk_h, "target_chars": BASE_CHARS}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
                    print(f"[{done}/{total}] A {lang} s{sid} {pos:<7} "
                          f"off={off:<4} n={rec['chars_rendered']:<5} "
                          f"CER={rec['cer']:.3f}")

                # B 臂：固定顶部，只变字数
                for level in FILL_LEVELS:
                    cond = "fill_max" if level is None else f"fill_{level}"
                    key = ("B", lang, sid, cond)
                    if key in finished:
                        continue
                    text = full if level is None else full[:level]
                    rec, n = run_one(model, tokenizer, text, 0)
                    rec |= {"arm": "B", "lang": lang, "sample_id": sid,
                            "condition": cond, "y_offset": 0,
                            "target_chars": level or len(full)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
                    print(f"[{done}/{total}] B {lang} s{sid} {cond:<9} "
                          f"n={n:<5} CER={rec['cer']:.3f}")


if __name__ == "__main__":
    main()
