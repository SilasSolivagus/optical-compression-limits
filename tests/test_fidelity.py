from sepia.eval.fidelity import char_error_rate


def test_完全一致为零():
    assert char_error_rate("abcdef", "abcdef") == 0.0


def test_完全不同为一():
    assert char_error_rate("abc", "") == 1.0


def test_单字替换():
    assert abs(char_error_rate("abcd", "abxd") - 0.25) < 1e-9


def test_空参考返回零():
    assert char_error_rate("", "abc") == 0.0
