# 光学上下文压缩到底受什么限制

*What Actually Limits Optical Context Compression*

> **一句话**：把文本渲染成图像喂给模型，精度会掉。既有工作都在报告*掉了多少*，
> 本项目测的是*为什么掉* —— 结论是三个各自独立的约束，而不是一个。
>
> **English**: [report](docs/report-en.md) · [2-page summary](docs/summary-en.md)

[![预注册](https://img.shields.io/badge/预注册-git%20时间戳可核验-4285F4)](docs/研究方案.md)
[![推理次数](https://img.shields.io/badge/受控推理-约%202400%20次-34A853)](results/)
[![结论修正](https://img.shields.io/badge/公开推翻自己-2%20次-EA4335)](#这份工作两次推翻了自己)

---

## 结论

![管线与三重约束](figures/fig0_pipeline_zh.svg)

```
① 字形可辨性   零压缩对照（压缩比 0.98×、token 预算充足）下，
               中文字号 7 仍有 82% 字符错误率 —— 没挤，就是看不清
② 识别容量     英文字号 12 下 800 字符 CER 0.0015；同字号填满至 12227 字符 → 0.408
               字形大小没变，CER 涨 270 倍 —— 这是容量，不是可辨性
③ 解码器长度   max_position_embeddings = 8192，
               字号够小时画布装得下而模型吐不出
```

**哪个先起作用取决于书写系统**：汉字字形一千四百余类，先撞①；拉丁字母仅数十类，先撞②。

实测送达上限：**英文 83 比特/视觉 token，中文 57**。
近乎无损的上限低得多 —— 英文字号 12 下约 2000 字符。

其余结论（扩大字符集不成立、字体字重抬不高上限、排版能救劣配置但抬不高天花板、
模型读的是字形不是语义）见[完整报告](docs/报告草稿.md)。

---

## 一个与压缩无关、但可能更有用的发现

**给 LLM 裁判一份完全空白的材料，它有 86% 的概率判「答对」。**

![裁判审计](figures/fig4_judge_zh.svg)

在提示词里明写「只看材料」「材料为空时必定判 0」，误判率只从 86% 降到 72%。
**把「要依据材料」写进提示词，并不能使模型依据材料判断。**

失效是特定于*信息缺失*的：给它一段无关但通顺的文本，它能正确判 0%。
实际后果是**一个不看材料的裁判会系统性偏袒产出通顺文本的方法** ——
这会污染任何比较「有损压缩」与「摘要式压缩」的评测。

现在大量评测用 LLM 打分，几乎没人跑这个探针。
288 次判定的原始数据在 [`results/judge_grounding.jsonl`](results/judge_grounding.jsonl)。

---

## 这份工作两次推翻了自己

保留完整记录，不是为了显得诚实，是因为**修正过程本身是结果的一部分**。

**一、「加粗填死字内空隙」的机制解释被证伪。**
RQ8 观察到加粗更差，据此预测更细的字重应当更好。RQ9 把字重铺成六档后，
曲线是 U 形而非单调，Thin 反而劣于 Regular。解释改写为双向机制。

![字重曲线](figures/fig3_weight_zh.svg)

**二、头条结论的排他性被推翻。**
初版结论是「瓶颈是字形可辨最小尺寸，**不是**编码器容量」。
RQ2b 的英文对照显示：字形完全可辨时，容量照样binding。那个「不是」不成立。
判据在跑之前写定，且**刻意设成偏向保护原结论** —— 只有上升不动才判我们错。

两次修正的判据、证据、以及被替换掉的措辞全部保留在报告 §3.3、§3.8、§4.5。

---

## 怎么核验每一个数字

**报告里的每个数字都由 `results/` 的原始数据经 `experiments/analyze_*.py` 算出。**

```bash
pip install -e .
python experiments/analyze_rq12.py     # 位置效应：位置解释 4.1%，容量 95.9%
python experiments/analyze_rq9.py      # 字重 U 形曲线与 H9a 的证伪
python experiments/analyze_v1.py       # 问答对比，二项 z 与配对 t 并列
python experiments/analyze_rq2b.py     # 送达天花板，判据触发解释 B
python scripts/make_figures.py         # 重新生成全部配图
```

判读脚本**把预注册的判据硬编码在内**，不接受运行时调整阈值 ——
这样事后改判据这件事在结构上做不到。

配图同理：`make_figures.py` 全部数字从 jsonl 读取，不硬编码，
**图与正文对不上在结构上不可能发生**。

---

## 目录

```
docs/
  报告草稿.md          完整报告（中文，10 个结果小节）
  report-en.md         完整报告（英文全译）
  summary-en.md        两页英文摘要
  研究方案.md          预注册文档 —— 每条假设与判据都早于对应实验提交
  进展记录.md          交接记录，含踩过的坑
  训练可行性.md        微调评估：MIT 可训、数据免费无限，但空间上限约 1.8 倍
experiments/           实验脚本 + 判读脚本，一一对应
results/               全部原始 jsonl，含被更正实验的首版数据
figures/               配图，中英各一版
scripts/               语料构建
sepia/                 渲染、压缩、评测的公共代码
```

**`results/` 里保留了被更正实验的首版数据**（`*_round1_*`、`*_oldjudge`、
`rq5_glyph_complexity`），没有删。看得到我们改了什么、为什么改。

---

## 局限（挑最要紧的三条，完整版见报告 §4）

- **optional stopping。** 早期两个实验在看到不显著后追加了样本，
  其名义 p 值不可信。RQ8 之后全部在跑前定死样本量。
- **裁判仍然是坏的。** 空材料误判率 72%。
  **本项目的任何单个准确率数值都不应被引用**，只能引用方法之间的排序。
- **没测微调。** 全部实验用冻结权重，故所有结论严格说只对该组权重成立。
  这是唯一可能推翻全部密度结论的方向，评估见 [`docs/训练可行性.md`](docs/训练可行性.md)。

---

## 语料

`data/` 下的语料主要取自维基百科（CC BY-SA 4.0），
`data/MANIFEST.json` 记录每个文件的 SHA256、来源与构建脚本，可核验一致性。

`corpus.txt` 另含开源书稿章节与 GitHub 中文 issue 讨论各若干段
（构建脚本与筛选门槛见 `scripts/build_corpus.py`）。

**语料不含任何模型生成文本** —— 生成文本的冗余结构与真实文本差异显著，
会使压缩结论偏乐观。

---

## 相关工作

- DeepSeek-OCR: Contexts Optical Compression — [arXiv 2510.18234](https://arxiv.org/abs/2510.18234)
- Optical Context Compression Is Just (Bad) Autoencoding — [arXiv 2512.03643](https://arxiv.org/abs/2512.03643)

**本项目的问答结果与后者一致而非相反。** 该文明确报告
"all compression methods outperform truncation for factual recall"，
其「视觉≈截断」仅针对语言建模任务，而本项目未测该任务。
本项目的贡献是把成因拆开，不是推翻其结论。

---

## 许可

代码 MIT。报告与配图 CC BY 4.0。语料的许可随其来源，见 `data/MANIFEST.json`。
