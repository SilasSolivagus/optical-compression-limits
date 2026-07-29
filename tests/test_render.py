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


def test_中文文本会换行():
    """Chinese text with no spaces must wrap character-by-character and render partial content."""
    # Build ~2000 chars of Chinese by repeating a sentence
    chinese_text = "这是一个测试句子用来验证中文文本的换行功能。" * 100  # ~2200 chars
    cfg = RenderConfig(canvas_size=1024, font_path=FONT, font_size=20)
    r = render_text(chinese_text, cfg)
    # Must overflow (not render everything)
    assert r.chars_rendered < r.chars_total
    # Must render meaningful content (not just 1 clipped line)
    assert r.chars_rendered >= 500


def test_中文小字号装得更多():
    """Smaller font size should fit more Chinese characters."""
    chinese_text = "中文字符测试文本用来验证字号对渲染数量的影响。" * 100
    big = render_text(chinese_text, RenderConfig(canvas_size=1024, font_path=FONT, font_size=20))
    small = render_text(chinese_text, RenderConfig(canvas_size=1024, font_path=FONT, font_size=8))
    assert small.chars_rendered > big.chars_rendered


def test_英文仍按词边界换行():
    """English text must still wrap at word boundaries, not split words."""
    text = "word " * 200
    cfg = RenderConfig(canvas_size=512, font_path=FONT, font_size=12)
    r = render_text(text, cfg)
    # Each "word " unit is 5 chars (word + space)
    # chars_rendered should be a multiple of 5 (whole words only)
    assert r.chars_rendered % 5 == 0, f"Expected multiple of 5, got {r.chars_rendered}"
