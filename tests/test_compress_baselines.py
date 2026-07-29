from sepia.compress.truncate import TruncateCompressor
from sepia.compress.summary import SummaryCompressor


# Fake LLM client for testing SummaryCompressor without network access
class FakeLLMClient:
    def __init__(self, response: str):
        self.response = response

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        return self.response


def test_截断结果不超预算():
    c = TruncateCompressor()
    text = "word " * 1000
    r = c.compress(text, budget_tokens=100)
    assert r.token_cost <= 100
    assert r.method == "truncate"


def test_截断保留开头():
    c = TruncateCompressor()
    text = "开头内容 " + "填充 " * 500
    r = c.compress(text, budget_tokens=50)
    assert r.text.startswith("开头内容")


def test_文本短于预算时原样返回():
    c = TruncateCompressor()
    r = c.compress("很短", budget_tokens=1000)
    assert r.text == "很短"


def test_摘要超预算时被截到预算内():
    # fake client returns a long string
    fake_llm = FakeLLMClient("word " * 2000)
    c = SummaryCompressor(fake_llm)
    r = c.compress("some text", budget_tokens=50)
    assert r.token_cost <= 50
    assert r.meta["clipped"] is True
    assert r.meta["raw_tokens"] > 50


def test_摘要未超预算时原样保留():
    # fake client returns a short string
    short_text = "很短的摘要"
    fake_llm = FakeLLMClient(short_text)
    c = SummaryCompressor(fake_llm)
    r = c.compress("some text", budget_tokens=500)
    assert r.text == short_text
    assert r.meta["clipped"] is False
    assert r.token_cost == r.meta["raw_tokens"]


def test_摘要method字段():
    fake_llm = FakeLLMClient("test output")
    c = SummaryCompressor(fake_llm)
    r = c.compress("input text", budget_tokens=100)
    assert r.method == "summary"
