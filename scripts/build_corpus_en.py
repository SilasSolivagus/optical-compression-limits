#!/usr/bin/env python3
"""构建英文对照语料 data/corpus_en.txt，供 RQ2 书写系统对比使用。

与 build_corpus.py 的中文语料保持体裁可比：同为百科正文，
题材同样覆盖人物、工程、历史、文化，避免体裁差异混入书写系统的效应。

质量门槛与中文语料对称：
  · 拉丁字母占比 >= 60%（对应中文的汉字占比 >= 60%）
  · 不含 CJK 字符
  · URL 残留 <= 1 处
  · 长度 1500-3000 字符

**长度以字符计而非词计**：渲染器按字符排版，画布能装多少字符
才是压缩实验关心的量。每字符的信息量差异由 RQ2 的判读脚本单独处理。
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "SepiaResearch/0.1 (compression benchmark; contact: dirctable@gmail.com)"
MIN_CHARS = 1500
MAX_CHARS = 3000
MIN_LATIN_RATIO = 0.60
MAX_URLS = 1
N_WANTED = 20
OUT = Path("data/corpus_en.txt")

# 题材与中文语料对齐：人物 / 工程 / 历史 / 文化各若干
EN_TITLES = [
    "Lu Xun", "Qian Xuesen", "Marie Curie", "Alan Turing", "Ada Lovelace",
    "Qinghai-Tibet Railway", "Dujiangyan", "Grand Canal (China)",
    "Movable type", "Printing press", "Mogao Caves", "Porcelain",
    "Peking University", "Bell Labs", "Apollo program",
    "Transcontinental railroad", "Lighthouse of Alexandria", "Silk Road",
    "Gutenberg Bible", "Library of Alexandria", "Antikythera mechanism",
    "Panama Canal", "Hoover Dam", "Eiffel Tower", "Great Wall of China",
]


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def clean(text: str) -> str:
    text = re.sub(r"==+[^=]+==+", "", text)         # 章节标题
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def latin_ratio(text: str) -> float:
    if not text:
        return 0.0
    return len(re.findall(r"[A-Za-z]", text)) / len(text)


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[一-鿿぀-ヿ]", text))


def acceptable(text: str) -> bool:
    return (MIN_CHARS <= len(text) <= MAX_CHARS
            and latin_ratio(text) >= MIN_LATIN_RATIO
            and not has_cjk(text)
            and len(re.findall(r"https?://", text)) <= MAX_URLS)


def chunk(text: str) -> list[str]:
    """按段落聚合成 MIN_CHARS~MAX_CHARS 的块，不切断段落。"""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 1 > MAX_CHARS:
            if len(buf) >= MIN_CHARS:
                chunks.append(buf.strip())
            buf = p
        else:
            buf = f"{buf}\n{p}" if buf else p
    if len(buf) >= MIN_CHARS:
        chunks.append(buf.strip())
    return chunks


def best_chunk(text: str) -> str | None:
    candidates = [c for c in chunk(text) if acceptable(c)]
    return max(candidates, key=latin_ratio) if candidates else None


def main() -> None:
    out: list[str] = []
    for title in EN_TITLES:
        if len(out) >= N_WANTED:
            break
        q = urllib.parse.quote(title)
        url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
               f"&explaintext=1&exsectionformat=plain&format=json&titles={q}")
        try:
            data = fetch_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {title}: {exc}")
            continue
        for page in data["query"]["pages"].values():
            picked = best_chunk(clean(page.get("extract", "")))
            if picked:
                out.append(picked)
                print(f"  {title}: {len(picked)} 字符, 拉丁 {latin_ratio(picked):.0%}")
            else:
                print(f"  [不合格] {title}")
        time.sleep(1)

    if len(out) < N_WANTED:
        print(f"\n⚠ 只取到 {len(out)} 段，少于目标 {N_WANTED} 段。"
              f"RQ2 的样本量以实际取到的为准，需在预注册中记录。")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n---\n".join(out[:N_WANTED]), encoding="utf-8")
    print(f"\n写入 {OUT}：{len(out[:N_WANTED])} 段")


if __name__ == "__main__":
    main()
