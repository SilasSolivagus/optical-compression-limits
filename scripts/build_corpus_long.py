#!/usr/bin/env python3
"""构建长文本流语料，供 RQ2b 的「画布填满」臂使用。

**为什么需要单独建**：RQ2 的 B 臂在英文小字号下失败——
把文本上限设为 9000 字符，而 1024 画布在字号 12 下能装约 12000 个拉丁字符，
20 个样本里只有 5 个溢出，画布没填满，该格数据无效。

字号越小画布装得越多，所需文本量按字号平方反比增长：
```
字号 16   英文约  6800 字符（RQ2 实测）
字号 12   约 12000
字号  9   约 21000
字号  7   约 35000
```
故需要每个样本 45000 字符、且样本之间尽量不重叠的长文本流。
现有 corpus_en.txt 总长仅约 5 万字符，远远不够。

**与主语料的区别**：不做 1500–3000 字符的分块，直接取维基百科整篇正文，
再首尾相接成一条长流。体裁门槛保持一致（百科正文、真人写作、无模型生成）。
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "SepiaResearch/0.1 (compression benchmark; contact: dirctable@gmail.com)"
TARGET_CHARS = 900_000        # 20 样本 × 45000 字符，允许部分重叠

# 取篇幅长的条目。题材仍覆盖人物／工程／历史／科学，与主语料一致。
EN_TITLES = [
    "World War II", "History of science", "Roman Empire", "Napoleon",
    "Albert Einstein", "Isaac Newton", "Charles Darwin", "Leonardo da Vinci",
    "History of mathematics", "Industrial Revolution", "Ancient Egypt",
    "Byzantine Empire", "Ottoman Empire", "History of China", "Renaissance",
    "Scientific Revolution", "Age of Enlightenment", "Cold War",
    "Apollo program", "Manhattan Project", "History of computing",
    "Evolution", "Astronomy", "Chemistry", "Geology", "Architecture",
    "Classical music", "History of India", "Japan", "Russia",
]
ZH_TITLES = [
    "中国历史", "第二次世界大战", "唐朝", "宋朝", "明朝", "清朝",
    "中国古代科技", "丝绸之路", "长城", "京杭大运河", "汉字",
    "中国哲学", "数学史", "天文学", "物理学", "化学", "生物学",
    "工业革命", "文艺复兴", "罗马帝国", "鲁迅", "北京大学",
    "青藏铁路", "都江堰", "敦煌莫高窟", "活字印刷术", "景德镇",
]


def fetch_extract(title: str, lang: str) -> str:
    """取整篇正文。

    中文必须带 variant=zh-cn 强制简体输出——中文维基同时服务简繁，
    默认返回的正文混有大量繁体字。RQ12 首轮的中文臂即因此作废：
    繁体字对该模型近似生僻字（见 RQ5b），会把 CER 推入重复生成崩溃区，
    在那里任何自变量都测不出效应。
    """
    q = urllib.parse.quote(title)
    url = (f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts"
           f"&explaintext=1&exsectionformat=plain&format=json&titles={q}")
    if lang == "zh":
        url += "&variant=zh-cn"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out = []
    for page in data["query"]["pages"].values():
        out.append(page.get("extract", ""))
    return "\n".join(out)


def clean(text: str) -> str:
    text = re.sub(r"==+[^=]+==+", " ", text)        # 章节标题
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text)                # 折叠为单空格，与渲染器口径一致
    return text.strip()


def build(titles: list[str], lang: str, out_path: Path) -> None:
    chunks: list[str] = []
    total = 0
    for title in titles:
        if total >= TARGET_CHARS:
            break
        try:
            text = clean(fetch_extract(title, lang))
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {title}: {exc}")
            continue
        if len(text) < 3000:
            print(f"  [太短] {title}: {len(text)}")
            continue
        chunks.append(text)
        total += len(text)
        print(f"  {title}: {len(text)} 字符（累计 {total}）")
        time.sleep(1)

    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(" ".join(chunks), encoding="utf-8")
    print(f"\n写入 {out_path}：{total} 字符，{len(chunks)} 篇")
    if total < TARGET_CHARS:
        print(f"⚠ 未达目标 {TARGET_CHARS}，样本窗口将有重叠，"
              f"须在预注册中声明其对独立性的影响")


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("both", "en"):
        print("=== 英文长流 ===")
        build(EN_TITLES, "en", Path("data/corpus_long_en.txt"))
    if which in ("both", "zh"):
        print("\n=== 中文长流 ===")
        build(ZH_TITLES, "zh", Path("data/corpus_long_zh_hans.txt"))


if __name__ == "__main__":
    main()
