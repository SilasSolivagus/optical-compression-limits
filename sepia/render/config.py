"""渲染参数。每个字段都是压缩效果的自变量。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RenderConfig:
    canvas_size: int          # 正方形画布边长，对应 DeepSeek-OCR 档位
    font_path: str
    font_size: int
    line_spacing: float = 1.2  # 行高 = font_size * line_spacing
    margin: int = 16
    columns: int = 1
    background: int = 255      # 灰度背景值
    foreground: int = 0        # 灰度前景值
    y_offset: int = 0          # 文本块起始纵坐标相对 margin 的额外下移量
    # y_offset 为 RQ12 位置效应对照而加。默认 0 时行为与此前完全一致，
    # 故不影响任何既有实验的复现。

    def slug(self) -> str:
        """用于结果文件命名的稳定标识。"""
        return (
            f"c{self.canvas_size}_f{self.font_size}"
            f"_l{self.line_spacing}_m{self.margin}_col{self.columns}"
        )
