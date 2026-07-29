from sepia.llm import count_tokens


def test_count_tokens_是正整数():
    assert count_tokens("hello world") > 0


def test_count_tokens_长文本更多():
    short = count_tokens("你好")
    long = count_tokens("你好" * 100)
    assert long > short
