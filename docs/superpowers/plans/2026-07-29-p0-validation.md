# Sepia P0 验证 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 一周内用自有数据回答两个问题——光学压缩在记忆任务上是否优于 LLM 摘要基线（V1），以及渲染策略是否显著影响压缩效果（V2）。

**Architecture:** 三层结构。`render` 层把文本排版成图像（本项目自研，DeepSeek 未涉及）；`compress` 层用统一接口封装三种压缩方案，产物统一为文本以保证可比；`eval` 层用裁判模型做问答评测。两个实验脚本消费这三层，输出 JSONL 结果供分析。

**Tech Stack:** Python 3.11+、PyTorch、transformers 4.46.3、Pillow、pytest、OpenAI 兼容 LLM API（默认 DeepSeek）

## Global Constraints

- Python 3.11 或 3.12。transformers 固定 `4.46.3`，tokenizers 固定 `0.20.3`（DeepSeek-OCR 官方要求，不得升级）
- 光学压缩需 NVIDIA GPU（CUDA + flash_attention_2 + bfloat16）。本地 macOS 无法运行，使用租用云 GPU
- 所有实验结果必须写入 `results/*.jsonl`，禁止仅打印到终端
- 所有实验必须可重跑且结果可复现：固定随机种子 `SEED = 20260729`，固定输入语料文件
- LLM 调用统一走 OpenAI 兼容接口，base_url 与 model 从环境变量 `SEPIA_LLM_BASE_URL`、`SEPIA_LLM_MODEL`、`SEPIA_LLM_API_KEY` 读取
- DeepSeek-OCR 分辨率档位与视觉 token 数固定对应：Tiny 512→64、Small 640→100、Base 1024→256、Large 1280→400
- **不实现 mean pooling 对照组。** 其产物为 embedding 而非文本，评测需要可接受 embedding 输入的模型，一周内不可行。三个文本产物方案（光学 / 摘要 / 截断）互相可比，且摘要是产品中的真实对手
- 中文注释，代码标识符用英文

---

## File Structure

| 文件 | 职责 |
|---|---|
| `sepia/render/config.py` | 渲染参数数据类 `RenderConfig` |
| `sepia/render/text_to_image.py` | 文本排版成图像，返回图像与溢出统计 |
| `sepia/compress/base.py` | 压缩方案统一接口与结果数据类 |
| `sepia/compress/optical.py` | DeepSeek-OCR 封装 |
| `sepia/compress/summary.py` | LLM 摘要基线 |
| `sepia/compress/truncate.py` | 截断基线 |
| `sepia/eval/corpus.py` | 语料加载与切分 |
| `sepia/eval/qa.py` | 问答对生成与评分 |
| `sepia/eval/fidelity.py` | 字符级还原保真度（CER） |
| `sepia/llm.py` | OpenAI 兼容客户端封装 |
| `experiments/exp1_baseline_compare.py` | 实验一：方案对照 |
| `experiments/exp2_render_sweep.py` | 实验二：渲染扫描 |
| `experiments/analyze.py` | 结果汇总与决策报告 |

---

## Task 1: 项目骨架与 LLM 客户端

**Files:**
- Create: `pyproject.toml`
- Create: `sepia/__init__.py`
- Create: `sepia/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: 无
- Produces: `LLMClient.complete(system: str, user: str, max_tokens: int = 1024) -> str`；`count_tokens(text: str) -> int`

- [ ] **Step 1: 创建 pyproject.toml**

```toml
[project]
name = "sepia"
version = "0.0.1"
requires-python = ">=3.11,<3.13"
dependencies = [
    "transformers==4.46.3",
    "tokenizers==0.20.3",
    "torch",
    "Pillow",
    "numpy",
    "einops",
    "easydict",
    "addict",
    "openai>=1.0",
    "tiktoken",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: 写失败的测试**

```python
# tests/test_llm.py
from sepia.llm import count_tokens


def test_count_tokens_是正整数():
    assert count_tokens("hello world") > 0


def test_count_tokens_长文本更多():
    short = count_tokens("你好")
    long = count_tokens("你好" * 100)
    assert long > short
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest tests/test_llm.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'sepia.llm'`

- [ ] **Step 4: 实现 sepia/llm.py**

```python
"""OpenAI 兼容的 LLM 客户端封装与 token 计数。"""
from __future__ import annotations

import os
from dataclasses import dataclass

import tiktoken
from openai import OpenAI

# 公开导出：全项目唯一的编码器实例，truncate 等模块复用它以保证口径一致
ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """统一的 token 计数口径。所有方案的 token 预算都以此为准。"""
    return len(ENCODER.encode(text))


@dataclass
class LLMClient:
    """从环境变量读取配置的 OpenAI 兼容客户端。"""

    base_url: str = ""
    model: str = ""
    api_key: str = ""

    def __post_init__(self) -> None:
        self.base_url = self.base_url or os.environ["SEPIA_LLM_BASE_URL"]
        self.model = self.model or os.environ["SEPIA_LLM_MODEL"]
        self.api_key = self.api_key or os.environ["SEPIA_LLM_API_KEY"]
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return resp.choices[0].message.content or ""
```

- [ ] **Step 5: 创建 sepia/__init__.py**

```python
"""Sepia：会褪色的记忆。"""
SEED = 20260729
```

- [ ] **Step 6: 运行测试确认通过**

Run: `pip install -e ".[dev]" && pytest tests/test_llm.py -v`
Expected: PASS，2 passed

- [ ] **Step 7: 提交**

```bash
git add pyproject.toml sepia/ tests/test_llm.py
git commit -m "feat: 项目骨架与 LLM 客户端"
```

---

## Task 2: 文本渲染器

这是本项目唯一的自研核心。DeepSeek-OCR 的输入是图像，「文本如何排版成图像」由我们决定，且该步骤直接决定压缩效果上限。

> **⚠️ 本任务下方 Step 4 的参考实现有 Critical 缺陷，执行时已被覆盖。**
> `text.split(" ")` 对中文无效——中文无空格，整段会变成单个「词」，
> 触发超宽兜底逻辑被当作单行画出并横向裁掉，而 `chars_rendered` 仍报告「全部渲染」。
> 本项目语料为中文（见 Task 6），该缺陷会让全部实验数据无声失效。
>
> 实际实现要求：空格优先分词，**单元超宽时按字符断行**，
> `chars_rendered` 只累计实际绘制的字符，并保证每轮迭代必然推进（不得死循环）。
> 以仓库中 `sepia/render/text_to_image.py` 的实际代码为准。

**Files:**
- Create: `sepia/render/__init__.py`
- Create: `sepia/render/config.py`
- Create: `sepia/render/text_to_image.py`
- Test: `tests/test_render.py`

**Interfaces:**
- Consumes: 无
- Produces: `RenderConfig(canvas_size, font_path, font_size, line_spacing, margin, columns)`；`render_text(text: str, config: RenderConfig) -> RenderResult`；`RenderResult(image: PIL.Image.Image, chars_rendered: int, chars_total: int)`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_render.py
from sepia.render.config import RenderConfig
from sepia.render.text_to_image import render_text

FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"


def test_渲染产出正方形画布():
    cfg = RenderConfig(canvas_size=512, font_path=FONT, font_size=12)
    r = render_text("hello world", cfg)
    assert r.image.size == (512, 512)


def test_短文本全部渲染无溢出():
    cfg = RenderConfig(canvas_size=512, font_path=FONT, font_size=12)
    text = "abc def"
    r = render_text(text, cfg)
    assert r.chars_rendered == r.chars_total == len(text)


def test_超长文本会溢出():
    cfg = RenderConfig(canvas_size=512, font_path=FONT, font_size=40)
    r = render_text("word " * 5000, cfg)
    assert r.chars_rendered < r.chars_total


def test_字号越小装得越多():
    text = "word " * 2000
    big = render_text(text, RenderConfig(canvas_size=512, font_path=FONT, font_size=24))
    small = render_text(text, RenderConfig(canvas_size=512, font_path=FONT, font_size=8))
    assert small.chars_rendered > big.chars_rendered
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_render.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'sepia.render'`

- [ ] **Step 3: 实现 sepia/render/config.py**

```python
"""渲染参数。每个字段都是压缩效果的自变量。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RenderConfig:
    canvas_size: int          # 正方形画布边长，对应 DeepSeek-OCR 档位
    font_path: str
    font_size: int
    line_spacing: float = 1.2  # 行高 = font_size * line_spacing
    margin: int = 16
    columns: int = 1
    background: int = 255      # 灰度背景值
    foreground: int = 0        # 灰度前景值

    def slug(self) -> str:
        """用于结果文件命名的稳定标识。"""
        return (
            f"c{self.canvas_size}_f{self.font_size}"
            f"_l{self.line_spacing}_m{self.margin}_col{self.columns}"
        )
```

- [ ] **Step 4: 实现 sepia/render/text_to_image.py**

```python
"""把文本排版成灰度图像。按空白切词，逐列填充，装不下的部分记为溢出。"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont


@dataclass
class RenderResult:
    image: Image.Image
    chars_rendered: int
    chars_total: int

    @property
    def overflow_ratio(self) -> float:
        if self.chars_total == 0:
            return 0.0
        return 1.0 - self.chars_rendered / self.chars_total


def render_text(text: str, config) -> RenderResult:
    size = config.canvas_size
    image = Image.new("L", (size, size), color=config.background)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(config.font_path, config.font_size)

    line_height = int(config.font_size * config.line_spacing)
    col_width = (size - 2 * config.margin) // config.columns
    max_y = size - config.margin

    words = text.split(" ")
    word_index = 0
    chars_rendered = 0

    for col in range(config.columns):
        x0 = config.margin + col * col_width
        y = config.margin
        while y + line_height <= max_y and word_index < len(words):
            line_words: list[str] = []
            while word_index < len(words):
                candidate = " ".join(line_words + [words[word_index]])
                if draw.textlength(candidate, font=font) > col_width:
                    break
                line_words.append(words[word_index])
                word_index += 1
            if not line_words:
                # 单词本身超过列宽，强制放入以避免死循环
                line_words = [words[word_index]]
                word_index += 1
            line = " ".join(line_words)
            draw.text((x0, y), line, font=font, fill=config.foreground)
            chars_rendered += len(line) + 1  # 计入分隔空格
            y += line_height

    chars_rendered = min(chars_rendered, len(text))
    return RenderResult(image=image, chars_rendered=chars_rendered, chars_total=len(text))
```

- [ ] **Step 5: 创建 sepia/render/__init__.py**

```python
from sepia.render.config import RenderConfig
from sepia.render.text_to_image import RenderResult, render_text

__all__ = ["RenderConfig", "RenderResult", "render_text"]
```

- [ ] **Step 6: 运行测试确认通过**

Run: `pytest tests/test_render.py -v`
Expected: PASS，4 passed

- [ ] **Step 7: 提交**

```bash
git add sepia/render/ tests/test_render.py
git commit -m "feat: 文本渲染器，支持字号/行距/分栏/边距调参"
```

---

## Task 3: 压缩方案统一接口与两个不需要 GPU 的基线

先做不依赖 GPU 的部分，这样 GPU 环境未就绪时也能推进。

**Files:**
- Create: `sepia/compress/__init__.py`
- Create: `sepia/compress/base.py`
- Create: `sepia/compress/truncate.py`
- Create: `sepia/compress/summary.py`
- Test: `tests/test_compress_baselines.py`

**Interfaces:**
- Consumes: `sepia.llm.LLMClient.complete`、`sepia.llm.count_tokens`
- Produces: `CompressionResult(text: str, token_cost: int, method: str, meta: dict)`；`TruncateCompressor().compress(text: str, budget_tokens: int) -> CompressionResult`；`SummaryCompressor(llm).compress(text: str, budget_tokens: int) -> CompressionResult`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_compress_baselines.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_compress_baselines.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'sepia.compress'`

- [ ] **Step 3: 实现 sepia/compress/base.py**

```python
"""压缩方案的统一契约。所有方案的产物必须是文本，以保证评测可比。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class CompressionResult:
    text: str          # 解压/还原后的文本，送入裁判模型
    token_cost: int    # 该方案实际占用的 token 数（光学方案为视觉 token 数）
    method: str
    meta: dict = field(default_factory=dict)


class Compressor(Protocol):
    def compress(self, text: str, budget_tokens: int) -> CompressionResult: ...
```

- [ ] **Step 4: 实现 sepia/compress/truncate.py**

```python
"""截断基线。Bad Autoencoding 论文称光学方案表现与其相当，故为关键下界。"""
from __future__ import annotations

from sepia.compress.base import CompressionResult
from sepia.llm import ENCODER  # 复用统一的 token 计数口径，避免两处编码器不一致


class TruncateCompressor:
    def compress(self, text: str, budget_tokens: int) -> CompressionResult:
        ids = ENCODER.encode(text)
        kept = ids[:budget_tokens]
        out = ENCODER.decode(kept)
        return CompressionResult(
            text=out,
            token_cost=len(kept),
            method="truncate",
            meta={"original_tokens": len(ids)},
        )
```

- [ ] **Step 5: 实现 sepia/compress/summary.py**

```python
"""LLM 摘要基线。这是产品中最可能被采用的朴素做法，也是本实验最关键的对手。"""
from __future__ import annotations

from sepia.compress.base import CompressionResult
from sepia.llm import LLMClient, count_tokens

_SYSTEM = (
    "你是一个信息压缩器。把用户给的文本压缩到指定长度以内，"
    "尽可能保留具体事实、数字、人名、时间和因果关系。"
    "只输出压缩后的内容，不要任何解释或前后缀。"
)


class SummaryCompressor:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def compress(self, text: str, budget_tokens: int) -> CompressionResult:
        user = f"请压缩到 {budget_tokens} 个 token 以内：\n\n{text}"
        out = self._llm.complete(_SYSTEM, user, max_tokens=budget_tokens)
        return CompressionResult(
            text=out,
            token_cost=count_tokens(out),
            method="summary",
            meta={"budget": budget_tokens},
        )
```

- [ ] **Step 6: 创建 sepia/compress/__init__.py**

```python
from sepia.compress.base import CompressionResult, Compressor
from sepia.compress.summary import SummaryCompressor
from sepia.compress.truncate import TruncateCompressor

__all__ = [
    "CompressionResult",
    "Compressor",
    "SummaryCompressor",
    "TruncateCompressor",
]
```

- [ ] **Step 7: 运行测试确认通过**

Run: `pytest tests/test_compress_baselines.py -v`
Expected: PASS，3 passed

- [ ] **Step 8: 提交**

```bash
git add sepia/compress/ tests/test_compress_baselines.py
git commit -m "feat: 压缩统一接口与截断/摘要两个基线"
```

---

## Task 4: GPU 环境与 DeepSeek-OCR 冒烟测试

这一步不写库代码，目的是确认云 GPU 上能跑通官方推理，并记录真实的视觉 token 数。

**Files:**
- Create: `scripts/smoke_deepseek_ocr.py`
- Create: `docs/环境搭建.md`

**Interfaces:**
- Consumes: `sepia.render.render_text`、`sepia.render.RenderConfig`
- Produces: 无代码接口。产出 `results/smoke.json`，确认档位与视觉 token 数对应关系

- [ ] **Step 1: 租用云 GPU 并记录环境**

选择任一提供 A100-40G 或 RTX 4090 的服务商。要求：CUDA 12.x、Python 3.11。
把服务商、机型、镜像、每小时价格记入 `docs/环境搭建.md`。

- [ ] **Step 2: 安装依赖并下载模型**

```bash
pip install torch transformers==4.46.3 tokenizers==0.20.3 \
    Pillow numpy einops easydict addict flash-attn --no-build-isolation
python -c "from transformers import AutoModel; AutoModel.from_pretrained('deepseek-ai/DeepSeek-OCR', trust_remote_code=True)"
```

- [ ] **Step 3: 写冒烟脚本**

```python
# scripts/smoke_deepseek_ocr.py
"""确认 DeepSeek-OCR 可运行，并记录各档位的真实视觉 token 数。"""
import json
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from sepia.render import RenderConfig, render_text

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

MODES = {
    "tiny": (512, 512, False),
    "small": (640, 640, False),
    "base": (1024, 1024, False),
    "large": (1280, 1280, False),
}
FONT = os.environ["SEPIA_FONT_PATH"]
SAMPLE = "The quick brown fox jumps over the lazy dog. " * 60

model_name = "deepseek-ai/DeepSeek-OCR"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    _attn_implementation="eager",
    trust_remote_code=True,
    use_safetensors=True,
)
model = model.eval().cuda().to(torch.bfloat16)

Path("results").mkdir(exist_ok=True)
Path("tmp").mkdir(exist_ok=True)
records = []
for name, (base_size, image_size, crop_mode) in MODES.items():
    cfg = RenderConfig(canvas_size=base_size, font_path=FONT, font_size=14)
    r = render_text(SAMPLE, cfg)
    img_path = f"tmp/smoke_{name}.png"
    r.image.save(img_path)

    out = model.infer(
        tokenizer,
        prompt="<image>\nFree OCR. ",
        image_file=img_path,
        output_path="tmp/",
        base_size=base_size,
        image_size=image_size,
        crop_mode=crop_mode,
        test_compress=True,
        save_results=False,
    )
    records.append({
        "mode": name,
        "base_size": base_size,
        "chars_rendered": r.chars_rendered,
        "chars_total": r.chars_total,
        "output_preview": str(out)[:300],
    })
    print(name, "ok")

Path("results/smoke.json").write_text(
    json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
)
```

- [ ] **Step 4: 运行冒烟脚本**

Run: `SEPIA_FONT_PATH=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf python scripts/smoke_deepseek_ocr.py`
Expected: 四个档位全部打印 ok，生成 `results/smoke.json`

- [ ] **Step 5: 在环境搭建文档中记录结论**

写明：各档位的实际显存占用、单张耗时、`test_compress=True` 输出的压缩率字段名与含义。
若某档位 OOM，记录可用的最大档位。

- [ ] **Step 6: 提交**

```bash
git add scripts/smoke_deepseek_ocr.py docs/环境搭建.md results/smoke.json
git commit -m "chore: DeepSeek-OCR 冒烟测试，确认四档位可运行"
```

---

## Task 5: 光学压缩器

**Files:**
- Create: `sepia/compress/optical.py`
- Modify: `sepia/compress/__init__.py`
- Test: `tests/test_optical.py`

**Interfaces:**
- Consumes: `sepia.render.render_text`、`sepia.render.RenderConfig`、`sepia.compress.base.CompressionResult`
- Produces: `OpticalCompressor(font_path: str, model=None, tokenizer=None)`；`.compress(text: str, budget_tokens: int) -> CompressionResult`；`MODE_BY_BUDGET: dict[int, tuple[int, int, bool]]`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_optical.py
import pytest

from sepia.compress.optical import MODE_BY_BUDGET, OpticalCompressor


def test_预算映射到四个官方档位():
    assert set(MODE_BY_BUDGET) == {64, 100, 256, 400}
    assert MODE_BY_BUDGET[256] == (1024, 1024, False)


def test_非法预算报错():
    c = OpticalCompressor(font_path="x", model=object(), tokenizer=object())
    with pytest.raises(ValueError, match="不支持的预算"):
        c.compress("abc", budget_tokens=137)


class FakeModel:
    """假的 DeepSeek-OCR，直接返回固定文本，避免测试依赖 GPU。"""

    def infer(self, *args, **kwargs):
        return "还原文本"


class FakeImage:
    def save(self, path):
        pass


class FakeRenderResult:
    def __init__(self):
        self.image = FakeImage()
        self.chars_rendered = 10
        self.chars_total = 10


def test_token_cost_等于档位视觉token数(monkeypatch):
    monkeypatch.setattr(
        "sepia.compress.optical.render_text",
        lambda text, cfg: FakeRenderResult(),
    )
    c = OpticalCompressor(font_path="x", model=FakeModel(), tokenizer=object())
    r = c.compress("abc", budget_tokens=100)
    assert r.token_cost == 100
    assert r.method == "optical"
    assert r.meta["chars_rendered"] == 10
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_optical.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'sepia.compress.optical'`

- [ ] **Step 3: 实现 sepia/compress/optical.py**

```python
"""光学压缩：文本 → 渲染成图像 → DeepSeek-OCR 编解码 → 文本。

token_cost 取该档位的视觉 token 数，这是该方案真实占用的上下文预算。
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from sepia.compress.base import CompressionResult
from sepia.render import RenderConfig, render_text

# 预算（视觉 token 数） -> (base_size, image_size, crop_mode)
MODE_BY_BUDGET: dict[int, tuple[int, int, bool]] = {
    64: (512, 512, False),
    100: (640, 640, False),
    256: (1024, 1024, False),
    400: (1280, 1280, False),
}


class OpticalCompressor:
    def __init__(self, font_path: str, model, tokenizer, render_config: RenderConfig | None = None) -> None:
        self._font_path = font_path
        self._model = model
        self._tokenizer = tokenizer
        self._render_config = render_config

    def compress(self, text: str, budget_tokens: int) -> CompressionResult:
        if budget_tokens not in MODE_BY_BUDGET:
            raise ValueError(f"不支持的预算 {budget_tokens}，仅支持 {sorted(MODE_BY_BUDGET)}")
        base_size, image_size, crop_mode = MODE_BY_BUDGET[budget_tokens]

        cfg = self._render_config or RenderConfig(
            canvas_size=base_size, font_path=self._font_path, font_size=14
        )
        rendered = render_text(text, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = str(Path(tmp) / "page.png")
            rendered.image.save(img_path)
            out = self._model.infer(
                self._tokenizer,
                prompt="<image>\nFree OCR. ",
                image_file=img_path,
                output_path=tmp,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                test_compress=True,
                save_results=False,
            )

        return CompressionResult(
            text=str(out),
            token_cost=budget_tokens,
            method="optical",
            meta={
                "chars_rendered": rendered.chars_rendered,
                "chars_total": rendered.chars_total,
                "render_config": cfg.slug(),
            },
        )
```

- [ ] **Step 4: 更新 sepia/compress/__init__.py**

```python
from sepia.compress.base import CompressionResult, Compressor
from sepia.compress.optical import MODE_BY_BUDGET, OpticalCompressor
from sepia.compress.summary import SummaryCompressor
from sepia.compress.truncate import TruncateCompressor

__all__ = [
    "CompressionResult",
    "Compressor",
    "MODE_BY_BUDGET",
    "OpticalCompressor",
    "SummaryCompressor",
    "TruncateCompressor",
]
```

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/test_optical.py -v`
Expected: PASS，3 passed

- [ ] **Step 6: 提交**

```bash
git add sepia/compress/optical.py sepia/compress/__init__.py tests/test_optical.py
git commit -m "feat: 光学压缩器，封装渲染与 DeepSeek-OCR 编解码"
```

---

## Task 6: 语料与问答评测

**Files:**
- Create: `sepia/eval/__init__.py`
- Create: `sepia/eval/corpus.py`
- Create: `sepia/eval/qa.py`
- Create: `data/corpus.txt`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `sepia.llm.LLMClient.complete`
- Produces: `load_passages(path: str, min_chars: int, max_chars: int) -> list[str]`；`QAItem(question: str, answer: str, kind: str)`；`build_qa(llm, passage: str, n_fact: int, n_gist: int) -> list[QAItem]`；`score_answers(llm, compressed_text: str, items: list[QAItem]) -> float`

- [ ] **Step 1: 准备语料**

`data/corpus.txt`：收集 20 段真实中文文本，每段 1500–3000 字，覆盖三类——
会议纪要或对话记录、产品文档或技术说明、新闻或人物报道。段落之间用 `\n---\n` 分隔。
语料必须是真实文本，不得使用生成内容，否则评测失真。

- [ ] **Step 2: 写失败的测试**

```python
# tests/test_eval.py
from sepia.eval.corpus import load_passages
from sepia.eval.qa import QAItem, parse_qa_response


def test_加载语料并过滤长度(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("短\n---\n" + "长" * 2000, encoding="utf-8")
    passages = load_passages(str(f), min_chars=100, max_chars=5000)
    assert len(passages) == 1


def test_解析问答响应():
    raw = '[{"question":"谁去了?","answer":"张三","kind":"fact"}]'
    items = parse_qa_response(raw)
    assert items == [QAItem(question="谁去了?", answer="张三", kind="fact")]


def test_解析容忍代码块包裹():
    raw = '```json\n[{"question":"q","answer":"a","kind":"gist"}]\n```'
    items = parse_qa_response(raw)
    assert len(items) == 1
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest tests/test_eval.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'sepia.eval'`

- [ ] **Step 4: 实现 sepia/eval/corpus.py**

```python
"""语料加载。段落以 --- 分隔，按字数过滤。"""
from __future__ import annotations

from pathlib import Path

SEPARATOR = "\n---\n"


def load_passages(path: str, min_chars: int = 1500, max_chars: int = 3000) -> list[str]:
    raw = Path(path).read_text(encoding="utf-8")
    parts = [p.strip() for p in raw.split(SEPARATOR)]
    return [p for p in parts if min_chars <= len(p) <= max_chars]
```

- [ ] **Step 5: 实现 sepia/eval/qa.py**

```python
"""基于原文生成问答对，并用裁判模型对压缩产物的作答评分。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from sepia.llm import LLMClient

_GEN_SYSTEM = (
    "你是评测集构建者。基于给定原文出题。"
    "fact 类问题必须能在原文中找到明确答案（具体数字、人名、时间、结论）。"
    "gist 类问题考察对整体主旨的理解。"
    '只输出 JSON 数组，每项形如 {"question":"","answer":"","kind":"fact"}，不要其他内容。'
)

_JUDGE_SYSTEM = (
    "你是评分员。给定一份可能有损的材料、一个问题和标准答案，"
    "判断依据该材料能否得出与标准答案一致的回答。"
    "只输出 1（一致）或 0（不一致），不要其他内容。"
)


@dataclass(frozen=True)
class QAItem:
    question: str
    answer: str
    kind: str


def parse_qa_response(raw: str) -> list[QAItem]:
    """容忍模型输出被 ```json 代码块包裹的情况。"""
    text = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    data = json.loads(text)
    return [
        QAItem(question=d["question"], answer=d["answer"], kind=d["kind"])
        for d in data
    ]


def build_qa(llm: LLMClient, passage: str, n_fact: int = 5, n_gist: int = 2) -> list[QAItem]:
    user = f"出 {n_fact} 道 fact 题和 {n_gist} 道 gist 题。\n\n原文：\n{passage}"
    return parse_qa_response(llm.complete(_GEN_SYSTEM, user, max_tokens=2048))


def score_answers(llm: LLMClient, compressed_text: str, items: list[QAItem]) -> float:
    if not items:
        return 0.0
    hits = 0
    for it in items:
        user = (
            f"材料：\n{compressed_text}\n\n"
            f"问题：{it.question}\n标准答案：{it.answer}"
        )
        verdict = llm.complete(_JUDGE_SYSTEM, user, max_tokens=4).strip()
        if verdict.startswith("1"):
            hits += 1
    return hits / len(items)
```

- [ ] **Step 6: 创建 sepia/eval/__init__.py**

```python
from sepia.eval.corpus import load_passages
from sepia.eval.qa import QAItem, build_qa, parse_qa_response, score_answers

__all__ = ["load_passages", "QAItem", "build_qa", "parse_qa_response", "score_answers"]
```

- [ ] **Step 7: 运行测试确认通过**

Run: `pytest tests/test_eval.py -v`
Expected: PASS，3 passed

- [ ] **Step 8: 提交**

```bash
git add sepia/eval/ data/corpus.txt tests/test_eval.py
git commit -m "feat: 语料加载与问答评测"
```

---

## Task 7: 字符级保真度

渲染扫描不需要问答，只需要衡量还原了多少字符。用 CER（字符错误率）。

**Files:**
- Create: `sepia/eval/fidelity.py`
- Modify: `sepia/eval/__init__.py`
- Test: `tests/test_fidelity.py`

**Interfaces:**
- Consumes: 无
- Produces: `char_error_rate(reference: str, hypothesis: str) -> float`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_fidelity.py
from sepia.eval.fidelity import char_error_rate


def test_完全一致为零():
    assert char_error_rate("abcdef", "abcdef") == 0.0


def test_完全不同为一():
    assert char_error_rate("abc", "") == 1.0


def test_单字替换():
    assert abs(char_error_rate("abcd", "abxd") - 0.25) < 1e-9


def test_空参考返回零():
    assert char_error_rate("", "abc") == 0.0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_fidelity.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'sepia.eval.fidelity'`

- [ ] **Step 3: 实现 sepia/eval/fidelity.py**

```python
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
```

- [ ] **Step 4: 更新 sepia/eval/__init__.py**

```python
from sepia.eval.corpus import load_passages
from sepia.eval.fidelity import char_error_rate
from sepia.eval.qa import QAItem, build_qa, parse_qa_response, score_answers

__all__ = [
    "load_passages",
    "char_error_rate",
    "QAItem",
    "build_qa",
    "parse_qa_response",
    "score_answers",
]
```

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/test_fidelity.py -v`
Expected: PASS，4 passed

- [ ] **Step 6: 提交**

```bash
git add sepia/eval/fidelity.py sepia/eval/__init__.py tests/test_fidelity.py
git commit -m "feat: 字符错误率度量"
```

---

## Task 8: 实验一 · 方案对照（回答 V1）

**Files:**
- Create: `experiments/exp1_baseline_compare.py`
- Create: `results/.gitkeep`

**Interfaces:**
- Consumes: 前述全部模块
- Produces: `results/exp1.jsonl`，每行一条 `{passage_id, method, budget, accuracy_fact, accuracy_gist, token_cost}`

- [ ] **Step 1: 写实验脚本**

```python
# experiments/exp1_baseline_compare.py
"""实验一：同等 token 预算下，三种压缩方案在记忆任务上的问答准确率对比。

回答 V1：光学压缩是否优于 LLM 摘要基线。
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from sepia import SEED
from sepia.compress import OpticalCompressor, SummaryCompressor, TruncateCompressor
from sepia.eval import build_qa, load_passages, score_answers
from sepia.llm import LLMClient

BUDGETS = [64, 100, 256, 400]  # 与 DeepSeek-OCR 官方档位对齐
OUT = Path("results/exp1.jsonl")


def main() -> None:
    random.seed(SEED)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    llm = LLMClient()
    passages = load_passages("data/corpus.txt")
    print(f"语料段落数：{len(passages)}")

    model_name = "deepseek-ai/DeepSeek-OCR"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name,
        _attn_implementation="eager",
        trust_remote_code=True,
        use_safetensors=True,
    )
    model = model.eval().cuda().to(torch.bfloat16)

    compressors = {
        "optical": OpticalCompressor(
            font_path=os.environ["SEPIA_FONT_PATH"], model=model, tokenizer=tokenizer
        ),
        "summary": SummaryCompressor(llm),
        "truncate": TruncateCompressor(),
    }

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            items = build_qa(llm, passage, n_fact=5, n_gist=2)
            facts = [i for i in items if i.kind == "fact"]
            gists = [i for i in items if i.kind == "gist"]

            # 上界参照：不压缩时的准确率
            base_fact = score_answers(llm, passage, facts)
            base_gist = score_answers(llm, passage, gists)
            f.write(json.dumps({
                "passage_id": pid, "method": "none", "budget": None,
                "accuracy_fact": base_fact, "accuracy_gist": base_gist,
                "token_cost": None,
            }, ensure_ascii=False) + "\n")

            for budget in BUDGETS:
                for name, c in compressors.items():
                    r = c.compress(passage, budget_tokens=budget)
                    rec = {
                        "passage_id": pid,
                        "method": name,
                        "budget": budget,
                        "accuracy_fact": score_answers(llm, r.text, facts),
                        "accuracy_gist": score_answers(llm, r.text, gists),
                        "token_cost": r.token_cost,
                        "meta": r.meta,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print(pid, name, budget, rec["accuracy_fact"])


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 用两段语料试跑**

先把 `data/corpus.txt` 临时缩减到 2 段，确认全流程无异常。
Run: `SEPIA_FONT_PATH=... python experiments/exp1_baseline_compare.py`
Expected: 生成 `results/exp1.jsonl`，含 2 × (1 + 4 × 3) = 26 行

- [ ] **Step 3: 恢复完整语料并跑全量**

Run: `SEPIA_FONT_PATH=... python experiments/exp1_baseline_compare.py`
Expected: 20 × 13 = 260 行

- [ ] **Step 4: 提交**

```bash
git add experiments/exp1_baseline_compare.py results/exp1.jsonl
git commit -m "exp: 实验一完成，方案对照数据"
```

---

## Task 9: 实验二 · 渲染扫描（回答 V2）

**Files:**
- Create: `experiments/exp2_render_sweep.py`

**Interfaces:**
- Consumes: `sepia.render`、`sepia.eval.char_error_rate`、`sepia.eval.length_ratio`
- Produces: `results/exp2.jsonl`，每行 `{passage_id, render_slug, font_size, line_spacing, columns, margin, chars_rendered, chars_total, cer, length_ratio}`

> **必须同时记录 `length_ratio`。** CER 被钳在 1.0，
> 「OCR 陷入重复幻觉、吐出远超原文的文本」与「什么都没识别出来」会得到相同的 1.0。
> 二者是性质完全不同的失败，只靠 CER 无法分辨，最优配置会选错。
> `length_ratio` 接近 0 表示识别不出内容，远大于 1 表示重复幻觉。

- [ ] **Step 1: 写扫描脚本**

```python
# experiments/exp2_render_sweep.py
"""实验二：固定画布 1024×1024（256 视觉 token），扫描渲染参数对还原保真度的影响。

回答 V2：渲染策略是否显著影响压缩效果。
"""
from __future__ import annotations

import itertools
import json
import os
import tempfile
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from sepia.eval import char_error_rate, load_passages
from sepia.render import RenderConfig, render_text

CANVAS = 1024
FONT_SIZES = [8, 10, 12, 14, 16, 20]
LINE_SPACINGS = [1.0, 1.2, 1.5]
COLUMNS = [1, 2]
MARGINS = [8, 24]
OUT = Path("results/exp2.jsonl")


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    font_path = os.environ["SEPIA_FONT_PATH"]

    model_name = "deepseek-ai/DeepSeek-OCR"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name,
        _attn_implementation="eager",
        trust_remote_code=True,
        use_safetensors=True,
    )
    model = model.eval().cuda().to(torch.bfloat16)

    passages = load_passages("data/corpus.txt")[:5]  # 扫描用 5 段即可，重点是参数维度
    grid = list(itertools.product(FONT_SIZES, LINE_SPACINGS, COLUMNS, MARGINS))
    print(f"配置组合数：{len(grid)}，段落数：{len(passages)}")

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for pid, passage in enumerate(passages):
            for font_size, line_spacing, columns, margin in grid:
                cfg = RenderConfig(
                    canvas_size=CANVAS,
                    font_path=font_path,
                    font_size=font_size,
                    line_spacing=line_spacing,
                    columns=columns,
                    margin=margin,
                )
                rendered = render_text(passage, cfg)
                with tempfile.TemporaryDirectory() as tmp:
                    img_path = str(Path(tmp) / "p.png")
                    rendered.image.save(img_path)
                    out = model.infer(
                        tokenizer,
                        prompt="<image>\nFree OCR. ",
                        image_file=img_path,
                        output_path=tmp,
                        base_size=CANVAS, image_size=CANVAS, crop_mode=False,
                        test_compress=True, save_results=False,
                    )
                # 只对实际渲染进画布的那部分文本计算 CER
                reference = passage[: rendered.chars_rendered]
                hypothesis = str(out)
                rec = {
                    "passage_id": pid,
                    "render_slug": cfg.slug(),
                    "font_size": font_size,
                    "line_spacing": line_spacing,
                    "columns": columns,
                    "margin": margin,
                    "chars_rendered": rendered.chars_rendered,
                    "chars_total": rendered.chars_total,
                    "cer": char_error_rate(reference, hypothesis),
                    # CER 钳在 1.0，重复幻觉与完全识别不出同分，靠本指标分辨
                    "length_ratio": length_ratio(reference, hypothesis),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(rec["render_slug"], round(rec["cer"], 3))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 单配置试跑**

把 `FONT_SIZES` 临时改成 `[12]`、`LINE_SPACINGS` 改成 `[1.2]`，确认流程通。
Run: `SEPIA_FONT_PATH=... python experiments/exp2_render_sweep.py`
Expected: 生成 4 行记录（1 × 1 × 2 × 2 × ... 取决于段落数）

- [ ] **Step 3: 恢复完整网格并跑全量**

Run: `SEPIA_FONT_PATH=... python experiments/exp2_render_sweep.py`
Expected: 6 × 3 × 2 × 2 × 5 = 360 行

- [ ] **Step 4: 提交**

```bash
git add experiments/exp2_render_sweep.py results/exp2.jsonl
git commit -m "exp: 实验二完成，渲染参数扫描数据"
```

---

## Task 10: 分析与决策报告

**Files:**
- Create: `experiments/analyze.py`
- Create: `docs/P0结论.md`

**Interfaces:**
- Consumes: `results/exp1.jsonl`、`results/exp2.jsonl`
- Produces: `results/summary.json`、`docs/P0结论.md`

- [ ] **Step 1: 写分析脚本**

```python
# experiments/analyze.py
"""汇总两个实验，输出决策所需的核心数字。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    exp1 = load("results/exp1.jsonl")
    exp2 = load("results/exp2.jsonl")

    # V1：各方案在各预算下的平均准确率
    by_key: dict[tuple, list[float]] = defaultdict(list)
    for r in exp1:
        key = (r["method"], r["budget"])
        by_key[key].append((r["accuracy_fact"] + r["accuracy_gist"]) / 2)
    v1 = {f"{m}@{b}": round(mean(v), 4) for (m, b), v in sorted(by_key.items(), key=lambda x: str(x[0]))}

    # V2：各渲染配置的平均 CER，取最优与最差
    by_slug: dict[str, list[float]] = defaultdict(list)
    for r in exp2:
        by_slug[r["render_slug"]].append(r["cer"])
    slug_avg = {s: round(mean(v), 4) for s, v in by_slug.items()}
    ranked = sorted(slug_avg.items(), key=lambda x: x[1])
    spread = round(ranked[-1][1] - ranked[0][1], 4) if ranked else 0.0

    # V4：保真度自评是否可靠。
    # 设计文档承诺读取时返回 fidelity，其依据是压缩档位。
    # 检验方式：以「不压缩」的准确率为满分基准，看光学各档位的相对准确率
    # 是否落在论文宣称的保真度附近（10× 约 97%，20× 约 60%）。
    base_by_pid = {
        r["passage_id"]: (r["accuracy_fact"] + r["accuracy_gist"]) / 2
        for r in exp1 if r["method"] == "none"
    }
    rel_by_budget: dict[int, list[float]] = defaultdict(list)
    for r in exp1:
        if r["method"] != "optical":
            continue
        base = base_by_pid.get(r["passage_id"], 0.0)
        if base <= 0:
            continue
        acc = (r["accuracy_fact"] + r["accuracy_gist"]) / 2
        rel_by_budget[r["budget"]].append(acc / base)
    v4 = {str(b): round(mean(v), 4) for b, v in sorted(rel_by_budget.items())}

    summary = {
        "v1_accuracy_by_method_budget": v1,
        "v2_best_render": ranked[:5],
        "v2_worst_render": ranked[-5:],
        "v2_cer_spread": spread,
        "v4_optical_relative_accuracy_by_budget": v4,
    }
    Path("results/summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行分析**

Run: `python experiments/analyze.py`
Expected: 生成 `results/summary.json` 并打印

- [ ] **Step 3: 写决策报告 docs/P0结论.md**

按以下模板填入真实数字，禁止留空：

```markdown
# P0 结论

## V1：光学压缩 vs 基线

| 预算 | 光学 | 摘要 | 截断 | 不压缩 |
|---|---|---|---|---|
| 64 | | | | |
| 100 | | | | |
| 256 | | | | |
| 400 | | | | |

**结论：**（三选一，并写明依据的数字）
- 光学在记忆任务上占优 → 保留光学实现与技术叙事，进入 P1
- 光学与其他方案相当 → 改用更简单的实现，产品概念不变，另寻技术叙事
- 光学显著劣于摘要基线 → 放弃光学实现，重新评估整体定位

## V2：渲染策略影响

- 最优配置：
- 最差配置：
- CER 极差：

**结论：**
- 若极差 > 0.10：渲染策略显著影响结果，本项目获得独立技术立足点
- 若极差 ≤ 0.10：渲染不是关键变量，不作为技术卖点

## V4：保真度自评是否可靠

以「不压缩」的准确率为满分基准，光学各档位的相对准确率：

| 预算 | 相对准确率 | 论文宣称保真度 | 是否吻合 |
|---|---|---|---|
| 64 | | | |
| 100 | | | |
| 256 | | ~97%（10× 压缩） | |
| 400 | | | |

**结论：**
- 若相对准确率与压缩档位单调对应：可以据档位对外报告 fidelity，
  产品核心机制「会说我记不太清了」成立
- 若无单调关系：fidelity 不能由档位推导，需另找依据，
  否则该卖点是空话

## 下一步
```

- [ ] **Step 4: 提交**

```bash
git add experiments/analyze.py results/summary.json docs/P0结论.md
git commit -m "docs: P0 结论与决策报告"
```

---

## 决策门槛（引自设计文档）

| V1 实测结果 | 决定 |
|---|---|
| 光学在记忆任务上占优 | 保留光学实现与技术叙事，全速推进 P1 |
| 光学与其他方案相当 | 改用实现更简单的方案，产品概念不变，另寻技术叙事 |
| 光学显著劣于摘要基线 | 放弃光学实现，重新评估整体定位 |

| V2 实测结果 | 决定 |
|---|---|
| CER 极差 > 0.10 | 渲染策略是独立技术立足点，纳入 P1 继续深挖 |
| CER 极差 ≤ 0.10 | 渲染不作为技术卖点 |
