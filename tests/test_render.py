from sepia.render.config import RenderConfig
from sepia.render.text_to_image import render_text

FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"


def test_渲染产出正方形画布():
    cfg = RenderConfig(canvas_size=512, font_path=FONT, font_size=12)
    r = render_text("hello world", cfg)
    assert r.image.size == (512, 512)


def test_短文本全部渲染无溢出():
    cfg = RenderConfig(canvas_size=512, font_path=FONT, font_size=12)
    text = "abc def"
    r = render_text(text, cfg)
    assert r.chars_rendered == r.chars_total == len(text)


def test_超长文本会溢出():
    cfg = RenderConfig(canvas_size=512, font_path=FONT, font_size=40)
    r = render_text("word " * 5000, cfg)
    assert r.chars_rendered < r.chars_total


def test_字号越小装得越多():
    text = "word " * 2000
    big = render_text(text, RenderConfig(canvas_size=512, font_path=FONT, font_size=24))
    small = render_text(text, RenderConfig(canvas_size=512, font_path=FONT, font_size=8))
    assert small.chars_rendered > big.chars_rendered
