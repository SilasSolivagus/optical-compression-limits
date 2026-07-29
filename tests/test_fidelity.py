from sepia.eval.fidelity import char_error_rate, length_ratio


def test_完全一致为零():
    assert char_error_rate("abcdef", "abcdef") == 0.0


def test_完全不同为一():
    assert char_error_rate("abc", "") == 1.0


def test_单字替换():
    assert abs(char_error_rate("abcd", "abxd") - 0.25) < 1e-9


def test_空参考返回零():
    assert char_error_rate("", "abc") == 0.0


def test_长度比值_相同长度为一():
    assert length_ratio("abcd", "wxyz") == 1.0


def test_长度比值_幻觉重复大于一():
    assert length_ratio("abc", "abcabcabcabc") == 4.0


def test_长度比值_识别不出接近零():
    assert length_ratio("abcdefghij", "a") == 0.1


def test_长度比值_空参考返回零():
    assert length_ratio("", "abc") == 0.0


def test_CER无法区分两类失败而长度比值可以():
    """CER被钳在1.0，两类失败无法区分；长度比值能区分。"""
    reference = "a" * 100  # 100字符参考
    hypothesis_a = ""  # 总损失：输出为空
    hypothesis_b = reference * 5  # 幻觉循环：输出是参考的5倍

    # CER 对两种情况都给出 1.0
    assert char_error_rate(reference, hypothesis_a) == 1.0
    assert char_error_rate(reference, hypothesis_b) == 1.0

    # 长度比值能区分
    assert length_ratio(reference, hypothesis_a) == 0.0
    assert length_ratio(reference, hypothesis_b) == 5.0
