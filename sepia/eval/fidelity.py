"""字符错误率。用于渲染策略扫描的还原保真度度量。"""
from __future__ import annotations


def _levenshtein(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_error_rate(reference: str, hypothesis: str) -> float:
    """0 表示完全还原，1 表示完全丢失。结果截断在 [0, 1]。"""
    if not reference:
        return 0.0
    return min(1.0, _levenshtein(reference, hypothesis) / len(reference))


def length_ratio(reference: str, hypothesis: str) -> float:
    """输出长度与参考长度之比。用于区分两类失败：
    比值接近 0 表示识别不出内容；比值远大于 1 表示模型陷入重复幻觉。
    CER 被钳在 1.0，这两种情况得分相同，必须靠本指标分辨。
    """
    if not reference:
        return 0.0
    return len(hypothesis) / len(reference)
