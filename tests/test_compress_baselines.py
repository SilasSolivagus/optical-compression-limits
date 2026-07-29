from sepia.compress.truncate import TruncateCompressor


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
