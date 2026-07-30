import pytest

from sepia.compress.optical import MODE_BY_BUDGET, OpticalCompressor
from sepia.render import RenderConfig


def test_预算映射到四个官方档位():
    assert set(MODE_BY_BUDGET) == {64, 100, 256, 400}
    assert MODE_BY_BUDGET[256] == (1024, 1024, False)


def test_非法预算报错():
    c = OpticalCompressor(font_path="x", model=object(), tokenizer=object())
    with pytest.raises(ValueError, match="不支持的预算"):
        c.compress("abc", budget_tokens=137)


class FakeModel:
    """假的 DeepSeek-OCR，直接返回固定文本，避免测试依赖 GPU。"""

    def __init__(self):
        self.last_kwargs = None

    def infer(self, *args, **kwargs):
        self.last_kwargs = kwargs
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
    fake_model = FakeModel()
    c = OpticalCompressor(font_path="x", model=fake_model, tokenizer=object())
    r = c.compress("abc", budget_tokens=100)
    assert r.token_cost == 100
    assert r.method == "optical"
    assert r.meta["chars_rendered"] == 10


def test_自定义画布与档位不匹配时报错(monkeypatch):
    monkeypatch.setattr(
        "sepia.compress.optical.render_text",
        lambda text, cfg: FakeRenderResult(),
    )
    render_config = RenderConfig(canvas_size=512, font_path="x", font_size=14)
    c = OpticalCompressor(font_path="x", model=FakeModel(), tokenizer=object(), render_config=render_config)
    with pytest.raises(ValueError, match="画布尺寸与档位不匹配"):
        c.compress("abc", budget_tokens=256)


def test_自定义画布与档位匹配时通过(monkeypatch):
    monkeypatch.setattr(
        "sepia.compress.optical.render_text",
        lambda text, cfg: FakeRenderResult(),
    )
    render_config = RenderConfig(canvas_size=1024, font_path="x", font_size=14)
    c = OpticalCompressor(font_path="x", model=FakeModel(), tokenizer=object(), render_config=render_config)
    r = c.compress("abc", budget_tokens=256)
    assert r.token_cost == 256
    assert isinstance(r, type(r))  # Should not raise


def test_传给模型的档位参数正确(monkeypatch):
    monkeypatch.setattr(
        "sepia.compress.optical.render_text",
        lambda text, cfg: FakeRenderResult(),
    )
    fake_model = FakeModel()
    c = OpticalCompressor(font_path="x", model=fake_model, tokenizer=object())

    c.compress("abc", budget_tokens=100)
    assert fake_model.last_kwargs["base_size"] == 640
    assert fake_model.last_kwargs["image_size"] == 640
    assert fake_model.last_kwargs["crop_mode"] is False

    c.compress("abc", budget_tokens=400)
    assert fake_model.last_kwargs["base_size"] == 1280
    assert fake_model.last_kwargs["image_size"] == 1280
    assert fake_model.last_kwargs["crop_mode"] is False


def test_传给模型的参数含eval_mode(monkeypatch):
    monkeypatch.setattr(
        "sepia.compress.optical.render_text",
        lambda text, cfg: FakeRenderResult(),
    )
    fake_model = FakeModel()
    c = OpticalCompressor(font_path="x", model=fake_model, tokenizer=object())
    c.compress("abc", budget_tokens=256)
    assert fake_model.last_kwargs["eval_mode"] is True


class FakeModelReturnsNone:
    """假的模型，infer() 返回 None，模拟不带 eval_mode=True 的行为。"""

    def infer(self, *args, **kwargs):
        return None


def test_模型返回None时报错(monkeypatch):
    monkeypatch.setattr(
        "sepia.compress.optical.render_text",
        lambda text, cfg: FakeRenderResult(),
    )
    c = OpticalCompressor(font_path="x", model=FakeModelReturnsNone(), tokenizer=object())
    with pytest.raises(RuntimeError, match="模型未返回文本"):
        c.compress("abc", budget_tokens=256)
