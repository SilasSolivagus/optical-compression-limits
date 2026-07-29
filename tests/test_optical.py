import pytest

from sepia.compress.optical import MODE_BY_BUDGET, OpticalCompressor


def test_预算映射到四个官方档位():
    assert set(MODE_BY_BUDGET) == {64, 100, 256, 400}
    assert MODE_BY_BUDGET[256] == (1024, 1024, False)


def test_非法预算报错():
    c = OpticalCompressor(font_path="x", model=object(), tokenizer=object())
    with pytest.raises(ValueError, match="不支持的预算"):
        c.compress("abc", budget_tokens=137)


class FakeModel:
    """假的 DeepSeek-OCR，直接返回固定文本，避免测试依赖 GPU。"""

    def infer(self, *args, **kwargs):
        return "还原文本"


class FakeImage:
    def save(self, path):
        pass


class FakeRenderResult:
    def __init__(self):
        self.image = FakeImage()
        self.chars_rendered = 10
        self.chars_total = 10


def test_token_cost_等于档位视觉token数(monkeypatch):
    monkeypatch.setattr(
        "sepia.compress.optical.render_text",
        lambda text, cfg: FakeRenderResult(),
    )
    c = OpticalCompressor(font_path="x", model=FakeModel(), tokenizer=object())
    r = c.compress("abc", budget_tokens=100)
    assert r.token_cost == 100
    assert r.method == "optical"
    assert r.meta["chars_rendered"] == 10
