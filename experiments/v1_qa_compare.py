#!/usr/bin/env python3
"""V1：同等 token 预算下，三种压缩方案的问答准确率对照。

这是决定「光学压缩是否真的可用」的实验。
exp0 已证明 83% 的字符准确率是可达的，但字符准确率不等于可用性——
错在无关紧要的字上无妨，错在人名、数字、否定词上则答案全错且错得自信。

方案：
  不压缩   上界基线
  光学     渲染为图像 → DeepSeek-OCR 编解码。字号取 16，
           该值由 exp0 实测为最优区间；用已知次优配置比较等于给自己放水
  摘要     LLM 压缩到预算内。产品中最可能被采用的朴素做法，是真正的对手
  截断     下界基线。Bad Autoencoding 称光学方案与其相当

预算取 DeepSeek-OCR 的四个原生档位，因为光学方案的 token 成本
由分辨率档位决定，不可连续调节。

注意：语料段落长 1828-2999 字，而 256 视觉 token 在字号 16 下约容 1600 字。
超出部分会被截掉——这是光学方案的真实代价，如实计入，不做特殊处理。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from sepia.compress import OpticalCompressor, SummaryCompressor, TruncateCompressor
from sepia.eval import build_qa, load_passages, score_answers
from sepia.llm import LLMClient
from sepia.render import RenderConfig

BUDGETS = [64, 100, 256, 400]
CANVAS_BY_BUDGET = {64: 512, 100: 640, 256: 1024, 400: 1280}
FONT_SIZE = 16            # exp0 实测最优区间
N_PASSAGES = 8
N_FACT, N_GIST = 4, 2
MODEL_PATH = os.environ.get("SEPIA_MODEL_PATH", "deepseek-ai/DeepSeek-OCR")
FONT_PATH = os.environ["SEPIA_FONT_PATH"]
OUT = Path("results/v1_qa_compare.jsonl")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        _attn_implementation="eager",
        trust_remote_code=True,
        use_safetensors=True,
    )
    return tokenizer, model.eval().cuda().to(torch.bfloat16)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    llm = LLMClient()
    tokenizer, model = load_model()

    passages = load_passages("data/corpus.txt")[:N_PASSAGES]
    passages = [" ".join(p.split()) for p in passages]
    print(f"语料 {len(passages)} 段")

    summary = SummaryCompressor(llm)
    truncate = TruncateCompressor()

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            # 出题基于完整原文，与压缩方案无关，保证三方考同一张卷子
            try:
                items = build_qa(llm, passage, n_fact=N_FACT, n_gist=N_GIST)
            except Exception as exc:  # noqa: BLE001
                # 解析失败会整段丢失，必须留痕而不是静默跳过
                print(f"p{pid} 出题失败，跳过该段：{exc}")
                f.write(json.dumps({"passage_id": pid, "error": "build_qa_failed",
                                    "detail": str(exc)[:200]}, ensure_ascii=False) + "\n")
                f.flush()
                continue

            facts = [i for i in items if i.kind == "fact"]
            gists = [i for i in items if i.kind == "gist"]

            base = {
                "passage_id": pid, "method": "none", "budget": None,
                "accuracy_fact": score_answers(llm, passage, facts),
                "accuracy_gist": score_answers(llm, passage, gists),
                "token_cost": None, "n_fact": len(facts), "n_gist": len(gists),
            }
            f.write(json.dumps(base, ensure_ascii=False) + "\n")
            f.flush()
            print(f"p{pid} 不压缩            事实{base['accuracy_fact']:.2f} "
                  f"概括{base['accuracy_gist']:.2f}")

            for budget in BUDGETS:
                optical = OpticalCompressor(
                    font_path=FONT_PATH, model=model, tokenizer=tokenizer,
                    render_config=RenderConfig(
                        canvas_size=CANVAS_BY_BUDGET[budget],
                        font_path=FONT_PATH, font_size=FONT_SIZE,
                    ),
                )
                for name, comp in (("optical", optical), ("summary", summary),
                                   ("truncate", truncate)):
                    try:
                        r = comp.compress(passage, budget_tokens=budget)
                    except Exception as exc:  # noqa: BLE001
                        print(f"p{pid} {name} @{budget} 压缩失败：{exc}")
                        f.write(json.dumps({"passage_id": pid, "method": name,
                                            "budget": budget, "error": str(exc)[:200]},
                                           ensure_ascii=False) + "\n")
                        f.flush()
                        continue
                    rec = {
                        "passage_id": pid, "method": name, "budget": budget,
                        "accuracy_fact": score_answers(llm, r.text, facts),
                        "accuracy_gist": score_answers(llm, r.text, gists),
                        "token_cost": r.token_cost, "meta": r.meta,
                        # 保存压缩产物：裁判提示词若再需修正，可仅重算评分
                        # 而无需重跑 GPU 推理。首轮未存，导致本次修正必须整体重跑。
                        "compressed_text": r.text[:4000],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"p{pid} {name:<9}@{budget:<4} 事实{rec['accuracy_fact']:.2f} "
                          f"概括{rec['accuracy_gist']:.2f}")


if __name__ == "__main__":
    main()
