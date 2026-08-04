"""把文本排版成灰度图像。按空白切词，逐列填充，装不下的部分记为溢出。

任何空白序列（空格、换行、制表符等）都被视为单个单词边界。
渲染后的布局不保留源文本的段落结构，只保留内容本身。
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont


@dataclass
class RenderResult:
    image: Image.Image
    chars_rendered: int
    chars_total: int

    @property
    def overflow_ratio(self) -> float:
        if self.chars_total == 0:
            return 0.0
        return 1.0 - self.chars_rendered / self.chars_total


def render_text(text: str, config) -> RenderResult:
    size = config.canvas_size
    image = Image.new("L", (size, size), color=config.background)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(config.font_path, config.font_size)

    line_height = int(config.font_size * config.line_spacing)
    col_width = (size - 2 * config.margin) // config.columns
    max_y = size - config.margin

    words = text.split()
    word_index = 0
    chars_rendered = 0

    y_start = config.margin + getattr(config, "y_offset", 0)

    for col in range(config.columns):
        x0 = config.margin + col * col_width
        y = y_start
        while y + line_height <= max_y and word_index < len(words):
            line_words: list[str] = []
            # Try to fit complete words (space-based wrapping)
            while word_index < len(words):
                candidate = " ".join(line_words + [words[word_index]])
                if draw.textlength(candidate, font=font) > col_width:
                    break
                line_words.append(words[word_index])
                word_index += 1

            if line_words:
                # Space-based wrapping: we have at least one word that fits
                line = " ".join(line_words)
                draw.text((x0, y), line, font=font, fill=config.foreground)
                chars_rendered += len(line)
                # Account for space before next word (if there is one)
                if word_index < len(words):
                    chars_rendered += 1
            else:
                # Character-level breaking: no words fit, break word into characters
                word = words[word_index]

                # Find longest character prefix that fits
                fitted = ""
                for char in word:
                    test = fitted + char
                    if draw.textlength(test, font=font) <= col_width:
                        fitted += char
                    else:
                        break

                # Guarantee termination: if nothing fits, draw at least one character
                if not fitted and word:
                    fitted = word[0]

                if fitted:
                    draw.text((x0, y), fitted, font=font, fill=config.foreground)
                    chars_rendered += len(fitted)

                    # Keep remainder for next line
                    remainder = word[len(fitted):]
                    if remainder:
                        words[word_index] = remainder
                    else:
                        word_index += 1

            y += line_height

    chars_rendered = min(chars_rendered, len(text))
    return RenderResult(image=image, chars_rendered=chars_rendered, chars_total=len(text))
