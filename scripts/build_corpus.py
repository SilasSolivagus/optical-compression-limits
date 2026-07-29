#!/usr/bin/env python3
"""构建评测语料 data/corpus.txt。

语料必须是真人写作的文本，不得使用模型生成内容——
生成文本的冗余结构与信息密度和真实文本差异显著，会使压缩实验结论偏乐观。

三类文体各取若干段，覆盖不同的信息密度：
  A 百科/人物事件  中文维基百科正文        CC BY-SA
  B 技术文档       中文开源项目文档         开源许可
  C 多人对话       GitHub 中文 issue 讨论   公开内容

质量门槛（不达标即丢弃，宁可少几段也不要脏数据）：
  · 中文字符占比 >= 60%   —— 否则测的是英文压缩率
  · URL 残留 <= 1 处
  · 长度 1500-3000 字

输出：data/corpus.txt，段落之间以 \\n---\\n 分隔。
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "SepiaResearch/0.1 (compression benchmark; contact: dirctable@gmail.com)"
MIN_CHARS = 1500
MAX_CHARS = 3000
MIN_HAN_RATIO = 0.60
MAX_URLS = 1
OUT = Path("data/corpus.txt")

QUOTA = {"wiki": 8, "docs": 6, "talk": 6}

WIKI_TITLES = [
    "鲁迅", "钱学森", "邓稼先", "费孝通", "青藏铁路",
    "汉字简化", "北京大学", "京杭大运河", "都江堰", "活字印刷术",
    "敦煌莫高窟", "景德镇瓷器",
]

# 取书稿与教程的正文章节，不取 README。
# README 天然中英混杂（安装命令、配置项、API 名），中文占比过不了门槛，
# 且它不代表"技术文档"这一文体的真实信息密度。
OSS_DOCS = [
    ("bojieli/ai-agent-book", "book/chapter1.md"),
    ("bojieli/ai-agent-book", "book/chapter2.md"),
    ("bojieli/ai-agent-book", "book/chapter3.md"),
    ("bojieli/ai-agent-book", "book/chapter4.md"),
    ("datawhalechina/hello-agents", "docs/chapter1/第一章 初识智能体.md"),
    ("datawhalechina/hello-agents", "docs/chapter2/第二章 智能体的构成基石.md"),
    ("datawhalechina/hello-agents", "docs/chapter10/第十章 智能体通信协议.md"),
    ("datawhalechina/hello-agents", "docs/chapter11/第十一章 Agentic-RL.md"),
    ("datawhalechina/hello-agents", "docs/chapter12/第十二章 智能体性能评估.md"),
]

ISSUE_QUERIES = [
    "comments:>12 in:body 我们 应该 方案",
    "comments:>12 in:body 这个 问题 讨论",
    "comments:>10 in:body 建议 实现 需求",
    "comments:>10 in:body 为什么 这样 设计",
    "comments:>10 in:body 觉得 可以 考虑",
]

# 政治敏感内容不进语料：与压缩性能无关，且会给项目带来不必要的麻烦
BLOCKED_REPOS = {"LiuZhongjing/996.ICU", "cirosantilli/china-dictatorship"}
BLOCKED_KEYWORDS = ("解体中国", "中共", "反共", "政治宣传")


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def gh(args: list[str]) -> str:
    return subprocess.run(
        ["gh", *args], capture_output=True, text=True, timeout=90
    ).stdout


def strip_markup(text: str) -> str:
    """剥掉 markdown 标记、代码块、链接与徽章，只留散文。"""
    text = re.sub(r"```.*?```", "", text, flags=re.S)          # 代码块
    text = re.sub(r"`[^`]*`", "", text)                        # 行内代码
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)           # 图片与徽章
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)       # 链接只留文字
    text = re.sub(r"<[^>]+>", "", text)                        # HTML 标签
    text = re.sub(r"https?://\S+", "", text)                   # 裸链接
    text = re.sub(r"^\s*[-*+=_]{3,}\s*$", "", text, flags=re.M)  # 分隔线，会污染段落切分
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.M)      # 标题符号
    text = re.sub(r"[|>*_]", "", text)                         # 表格与强调符号
    return text


def clean(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def han_ratio(text: str) -> float:
    if not text:
        return 0.0
    return len(re.findall(r"[一-鿿]", text)) / len(text)


def acceptable(text: str) -> bool:
    if not (MIN_CHARS <= len(text) <= MAX_CHARS):
        return False
    if han_ratio(text) < MIN_HAN_RATIO:
        return False
    if len(re.findall(r"https?://", text)) > MAX_URLS:
        return False
    if any(k in text for k in BLOCKED_KEYWORDS):
        return False
    return True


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
    """取中文占比最高的那一块。

    开源项目 README 的开头往往是徽章、双语切换链接和英文简介，
    直接取第一块会拿到几乎没有中文的内容。
    """
    candidates = [c for c in chunk(text) if acceptable(c)]
    if not candidates:
        return None
    return max(candidates, key=han_ratio)


def collect_wiki() -> list[str]:
    out = []
    for title in WIKI_TITLES:
        if len(out) >= QUOTA["wiki"]:
            break
        q = urllib.parse.quote(title)
        url = (
            "https://zh.wikipedia.org/w/api.php?action=query&prop=extracts"
            f"&explaintext=1&exsectionformat=plain&format=json&titles={q}"
        )
        try:
            data = fetch_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {title}: {exc}")
            continue
        for page in data["query"]["pages"].values():
            picked = best_chunk(clean(strip_markup(page.get("extract", ""))))
            if picked:
                out.append(picked)
                print(f"  维基 {title}: {len(picked)} 字, 中文 {han_ratio(picked):.0%}")
            else:
                print(f"  [不合格] 维基 {title}")
        time.sleep(1)
    return out


def collect_oss_docs() -> list[str]:
    out = []
    for repo, path in OSS_DOCS:
        if len(out) >= QUOTA["docs"]:
            break
        if repo in BLOCKED_REPOS:
            continue
        # 章节文件名含中文与空格，必须编码
        encoded = urllib.parse.quote(path)
        raw = gh(["api", f"repos/{repo}/contents/{encoded}", "--jq", ".content"])
        if not raw.strip():
            print(f"  [跳过] {repo}/{path}: 取不到")
            continue
        try:
            text = base64.b64decode(raw.strip()).decode("utf-8", errors="ignore")
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {repo}: {exc}")
            continue
        picked = best_chunk(clean(strip_markup(text)))
        if picked:
            out.append(picked)
            print(f"  文档 {repo}: {len(picked)} 字, 中文 {han_ratio(picked):.0%}")
        else:
            print(f"  [不合格] 文档 {repo}（中文占比或长度不达标）")
    return out


def collect_issue_threads() -> list[str]:
    """把 issue 正文与评论拼成一段多人对话记录。"""
    out: list[str] = []
    seen: set[str] = set()
    for query in ISSUE_QUERIES:
        if len(out) >= QUOTA["talk"]:
            break
        raw = gh([
            "api", "-X", "GET", "search/issues",
            "-f", f"q={query}", "-f", "per_page=15",
            "--jq", '.items[]? | (.repository_url|split("/")|.[-2:]|join("/")) + " " + (.number|tostring)',
        ])
        for line in raw.strip().splitlines():
            if len(out) >= QUOTA["talk"]:
                break
            parts = line.split()
            if len(parts) != 2:
                continue
            repo, num = parts
            key = f"{repo}#{num}"
            if key in seen or repo in BLOCKED_REPOS:
                continue
            seen.add(key)
            body = gh(["api", f"repos/{repo}/issues/{num}", "--jq", '.title + "\\n" + (.body // "")'])
            comments = gh([
                "api", f"repos/{repo}/issues/{num}/comments?per_page=50",
                "--jq", '.[] | .user.login + "：" + (.body // "")',
            ])
            picked = best_chunk(clean(strip_markup(f"{body}\n{comments}")))
            if picked:
                out.append(picked)
                print(f"  讨论 {key}: {len(picked)} 字, 中文 {han_ratio(picked):.0%}")
            time.sleep(1)
    return out


def main() -> None:
    print("A 类 · 维基百科")
    wiki = collect_wiki()
    print("B 类 · 开源项目文档")
    docs = collect_oss_docs()
    print("C 类 · 多人讨论")
    talk = collect_issue_threads()

    picked = wiki + docs + talk
    # 分隔符必须不出现在正文中，strip_markup 已移除独立的 --- 行
    assert all("\n---\n" not in p for p in picked), "正文含分隔符，会破坏切分"

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n---\n".join(picked), encoding="utf-8")

    print(f"\n配比 维基 {len(wiki)} / 文档 {len(docs)} / 讨论 {len(talk)}")
    print(f"共 {len(picked)} 段，写入 {OUT}")
    if picked:
        lens = [len(p) for p in picked]
        ratios = [han_ratio(p) for p in picked]
        print(f"长度 最短 {min(lens)} / 最长 {max(lens)} / 平均 {sum(lens)//len(lens)}")
        print(f"中文占比 最低 {min(ratios):.0%} / 平均 {sum(ratios)/len(ratios):.0%}")
    for name, got, want in (("维基", len(wiki), QUOTA["wiki"]),
                            ("文档", len(docs), QUOTA["docs"]),
                            ("讨论", len(talk), QUOTA["talk"])):
        if got < want:
            print(f"[不足] {name}类只有 {got} 段，目标 {want} 段——需补充来源")


if __name__ == "__main__":
    main()
