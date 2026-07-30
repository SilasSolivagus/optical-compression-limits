"""光学压缩：文本 → 渲染成图像 → DeepSeek-OCR 编解码 → 文本。

token_cost 取该档位的视觉 token 数，这是该方案真实占用的上下文预算。
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from sepia.compress.base import CompressionResult
from sepia.render import RenderConfig, render_text

# 预算（视觉 token 数） -> (base_size, image_size, crop_mode)
MODE_BY_BUDGET: dict[int, tuple[int, int, bool]] = {
    64: (512, 512, False),
    100: (640, 640, False),
    256: (1024, 1024, False),
    400: (1280, 1280, False),
}


class OpticalCompressor:
    def __init__(self, font_path: str, model, tokenizer, render_config: RenderConfig | None = None) -> None:
        self._font_path = font_path
        self._model = model
        self._tokenizer = tokenizer
        self._render_config = render_config

    def compress(self, text: str, budget_tokens: int) -> CompressionResult:
        if budget_tokens not in MODE_BY_BUDGET:
            raise ValueError(f"不支持的预算 {budget_tokens}，仅支持 {sorted(MODE_BY_BUDGET)}")
        base_size, image_size, crop_mode = MODE_BY_BUDGET[budget_tokens]

        if self._render_config is not None and self._render_config.canvas_size != base_size:
            raise ValueError(
                f"画布尺寸与档位不匹配: 配置 canvas_size={self._render_config.canvas_size}, 需要 base_size={base_size}"
            )

        cfg = self._render_config or RenderConfig(
            canvas_size=base_size, font_path=self._font_path, font_size=14
        )
        rendered = render_text(text, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = str(Path(tmp) / "page.png")
            rendered.image.save(img_path)
            # eval_mode=True 时模型返回识别文本；False 时仅流到 stdout 返回 None
            # 必须使用 eval_mode=True 才能获取 OCR 输出，否则会捕获字符串 "None"，腐蚀所有测量
            out = self._model.infer(
                self._tokenizer,
                prompt="<image>\nFree OCR. ",
                image_file=img_path,
                output_path=tmp,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                test_compress=True,
                save_results=False,
                eval_mode=True,
            )

        if out is None:
            raise RuntimeError(
                "模型未返回文本：model.infer() 返回 None。请检查是否传入了 eval_mode=True。"
            )

        return CompressionResult(
            text=str(out),
            token_cost=budget_tokens,
            method="optical",
            meta={
                "chars_rendered": rendered.chars_rendered,
                "chars_total": rendered.chars_total,
                "render_config": cfg.slug(),
            },
        )
