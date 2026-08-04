#!/usr/bin/env python3
"""构建高质量中文长流语料，供 RQ12 中文臂重跑使用。

**为什么现有两份都不行**：
```
data/corpus.txt              质量干净（CER 0.077）但仅 5.6 万字符，
                             20 个 6000 字窗口会重叠 58%，样本不独立
data/corpus_long_zh.txt      混繁体，把模型推入重复生成崩溃区（lr 3.33），已作废
data/corpus_long_zh_hans.txt 繁体已修（lr 1.19），但 CER 起点 0.40 太高——
                             百科长条目专有名词、年代、外文名过密，
                             填充臂一加字就撞 1.0 天花板，测不出曲线
```

**本脚本 = 精选语料的质量门槛 + 长度**：
沿用 build_corpus.py 的门槛（中文占比 >=60%、URL <=1），
强制 variant=zh-cn 出简体，取人物与事件类条目（叙述性强、专名密度低），
按段落切块后只保留合格块，拼成长流。
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "SepiaResearch/0.1 (compression benchmark; contact: dirctable@gmail.com)"
MIN_HAN_RATIO = 0.60
MAX_URLS = 1
BLOCK = 1200                 # 切块粒度，与主语料同量级
TARGET = 150_000             # 20 个 6000 字窗口，重叠 <10%
OUT = Path("data/corpus_zh_stream.txt")

# 叙述性条目为主：人物传记与事件。避开「化学」「天文学」这类术语密集的学科总论。
TITLES = [
    "鲁迅", "钱学森", "邓稼先", "费孝通", "老舍", "巴金", "沈从文", "朱自清",
    "梅兰芳", "齐白石", "徐悲鸿", "华罗庚", "竺可桢", "茅以升", "詹天佑",
    "李四光", "袁隆平", "屠呦呦", "杨振宁", "苏步青", "陈景润", "林徽因",
    "梁思成", "胡适", "蔡元培", "张爱玲", "曹禺", "冰心", "丰子恺", "叶圣陶",
    "青藏铁路", "都江堰", "京杭大运河", "长城", "故宫", "颐和园", "布达拉宫",
    "活字印刷术", "造纸术", "指南针", "丝绸之路", "郑和下西洋", "唐诗", "宋词",
    "北京大学", "清华大学", "西南联合大学", "敦煌莫高窟", "景德镇", "苏州园林",
]


def fetch(title: str) -> str:
    q = urllib.parse.quote(title)
    url = ("https://zh.wikipedia.org/w/api.php?action=query&prop=extracts"
           f"&explaintext=1&exsectionformat=plain&format=json&variant=zh-cn&titles={q}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "\n".join(p.get("extract", "") for p in data["query"]["pages"].values())


def han_ratio(t: str) -> float:
    return len(re.findall(r"[一-鿿]", t)) / len(t) if t else 0.0


def blocks(text: str):
    """按段落聚合成 BLOCK 量级的块，只保留达标的块。"""
    text = re.sub(r"==+[^=]+==+", "\n", text)
    text = re.sub(r"https?://\S+", " ", text)
    buf = ""
    for para in (p.strip() for p in text.split("\n") if p.strip()):
        buf = f"{buf} {para}" if buf else para
        if len(buf) >= BLOCK:
            b = " ".join(buf.split())
            if han_ratio(b) >= MIN_HAN_RATIO and len(re.findall(r"https?://", b)) <= MAX_URLS:
                yield b
            buf = ""


def main() -> None:
    kept, total, dropped = [], 0, 0
    for title in TITLES:
        if total >= TARGET:
            break
        try:
            text = fetch(title)
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {title}: {exc}")
            continue
        got = 0
        for b in blocks(text):
            kept.append(b)
            total += len(b)
            got += len(b)
        if got:
            print(f"  {title}: 合格 {got} 字符（累计 {total}）")
        else:
            dropped += 1
            print(f"  [无合格块] {title}")
        time.sleep(1)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(" ".join(kept), encoding="utf-8")
    print(f"\n写入 {OUT}：{total} 字符，{len(kept)} 块，{dropped} 个条目无合格块")
    print(f"20 个 6000 字窗口的重叠率："
          f"{max(0.0, 1 - ((total - 6000) // 20) / 6000):.0%}")


if __name__ == "__main__":
    main()
