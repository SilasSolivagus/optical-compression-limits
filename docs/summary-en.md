# What Actually Limits Optical Context Compression

**Three separable constraints: glyph legibility, recognition capacity, and decoder output length**

*Extended abstract. Full report, pre-registration, raw data, and analysis scripts: https://github.com/SilasSolivagus/optical-compression-limits*

---

## The question

DeepSeek-OCR ([arXiv 2510.18234](https://arxiv.org/abs/2510.18234)) proposes carrying long
contexts as images, sidestepping the quadratic cost of attention. It reports 97% OCR accuracy
below 10× compression, falling to ~60% at 20×. *Optical Context Compression Is Just (Bad)
Autoencoding* ([arXiv 2512.03643](https://arxiv.org/abs/2512.03643)) questions the approach,
reporting that vision matches truncation for language modeling and loses to a learned
hierarchical encoder at every compression ratio.

Both report **how much** accuracy falls. Neither asks **what makes it fall**. That question
decides whether the approach is worth further investment:

| If the bottleneck is… | Then… |
|---|---|
| encoder capacity | use a bigger encoder, tune the ratio — an engineering problem |
| the physical legibility of glyphs | independent of the encoder, bounded by rendering physics |
| the decoder's language prior | the channel carries semantics, not glyphs — arbitrary data won't fit |

Existing work cannot separate these, because font size, information content, and compression
ratio are confounded: raising the compression ratio necessarily shrinks the text.

**One premise deserves emphasis.** These models take images, not text. Using one to compress a
textual context requires rendering the text yourself — **a step outside the scope of the original
paper**. Font, size, leading, and layout are therefore free parameters that directly determine
the outcome. All of the work below lives in that layer.

## Method

We decouple the confounded variables and measure each in isolation. Approximately 2,400
inferences with DeepSeek-OCR on an RTX 4090, across 12 pre-registered research questions.
Corpora are 20 human-written passages per language (Chinese and English encyclopedia prose,
no model-generated text). Every hypothesis and falsification criterion was committed to git
**before** the corresponding experiment ran; timestamps are verifiable in the history.

The pivotal design is a **zero-compression control**: place a small amount of text on a full
canvas so the compression ratio approaches 1 and the token budget is ample. If small type still
fails there, "it didn't fit" is eliminated as an explanation.

## Findings

### 1. Three constraints, not one

**Glyph legibility.** Under zero compression (ratio 0.98×, ample token budget), Chinese at font
size 7 still yields 82% character error rate. Nothing was squeezed; it simply cannot be read.

**Recognition capacity.** English at size 12 is essentially perfect at 800 characters
(CER 0.0015). Filling the same canvas at the same font size with 12,227 characters raises CER to
0.408. **Glyph size is unchanged; only the amount of text differs.** This is capacity, not
legibility.

**Decoder output length.** `max_position_embeddings` is 8192. Below size 12 for English, the
canvas holds more text than the decoder can emit (`length_ratio` 0.55 at size 9, 0.08 at size 7).
The binding constraint moves to the decoder.

**Which binds first depends on the writing system.** Chinese must distinguish ~1,400 glyph
classes and hits legibility first; Latin has a few dozen and hits capacity first.

We tested the obvious confound. A **position control** (same 800 characters rendered at the top,
middle, and bottom of the canvas) shows position accounts for **4.1%** of the capacity effect;
the remaining 95.9% is capacity.

### 2. Measured ceilings

On a 1024×1024 canvas (256 vision tokens):

| | Peak delivered | Per vision token |
|---|---|---|
| English | ~21,200 bits (size 12) | 83 bits |
| Chinese | ~14,700 bits (size 22) | 57 bits |

**The near-lossless ceiling is far lower**: English at size 12 holds 2,000 characters at
CER 0.0033, but 4,000 characters already degrades to 0.1478.

### 3. Enlarging the character set does not work

A 2×2 design separating character *frequency* from glyph *complexity* finds the dominant cause of
failure is "the model has not seen this glyph" (main-effect ratio 6.96), not stroke count. Rare
characters remain at CER 0.996 even at size 22 — **not illegible, unrecognized; enlarging does not
help.** The reliably-recognized symbol set measures ~1,400 glyphs (10.5 bits/glyph), *below* the
~12 bits of common Chinese characters.

### 4. The decoder reads glyphs, not meaning

Three conditions with *identical character multisets*, differing only in linguistic structure
(original text / 3-character-block shuffle / fully random permutation). The language-prior
contribution decays monotonically with font size and reaches zero: at size 22 the difference
between real text and a fully random string is −0.003.

### 5. Typography: fonts cannot raise the ceiling; layout can rescue a bad operating point

Thirteen fonts across six weights (600 inferences): **none** met the pre-registered threshold.
Noto Sans Regular already sits at the optimum — too heavy fills in the counters, too light breaks
the strokes.

Layout is different. At size 12, changing leading from 1.2 to 1.5 moves CER from 0.655 to 0.221
**at identical character count** (+129% effective characters, t = 5.51). But measured against the
best previously-known configuration the ceiling moves only +5.6% (n.s.). **Layout parameters
rescue a poor operating point; they do not raise the ceiling.**

### 6. A methodological result: LLM judges do not read the material

Task accuracy here is scored by an LLM judge, so the judge itself was audited: same questions,
substituted material, 288 graded decisions.

| Material | Initial prompt | Revised prompt |
|---|---|---|
| Full text | 100% | 100% |
| **Empty** | **86%** | **72%** |
| Garbled | 8% | 33% |
| Unrelated passage | 0% | 0% |

**Given a completely blank document, the judge scores the answer "correct" 86% of the time.** It is
not reading the material; it is answering from its own knowledge. Writing *"only use the material"*
and *"if the material is empty, always output 0"* explicitly into the prompt moved the error rate
only from 86% to 72%.

The failure is specific to *missing* information: given an unrelated but fluent passage, both
prompts correctly score 0%. Unrelated material gives the judge something to check against and
fail; empty material gives it nothing, so it falls back on itself.

**Consequence for evaluation generally**: an ungrounded judge systematically favors methods that
produce fluent text. Re-scoring with the revised judge moved summarization down by 0.094–0.125
while optical and truncation barely moved.

## Relation to prior work

Our QA results **replicate rather than contradict** the critique. That paper explicitly reports
"all compression methods outperform truncation for factual recall"; its "vision ≈ truncation"
claim is **specific to language modeling**, which we did not test. Note also that the baseline
families differ: they compare against representation-space methods (mean pooling, a learned
hierarchical encoder), we compare against text-space methods (summarization, truncation). The two
are not interchangeable.

**Our contribution is the causal decomposition, not a refutation.**

## Limitations

Stated plainly, worst first.

- **Optional stopping.** Two early experiments added samples after seeing non-significant results.
  Their nominal p-values are not trustworthy. Every experiment from RQ8 onward fixed the sample
  size before running.
- **The judge is still broken.** 72% false-positive rate on empty material. **No absolute accuracy
  number in this work should be cited**; only the method ordering, which is conservative.
- **No fine-tuning.** All results use frozen off-the-shelf weights. This is the single largest
  untested direction and the one most likely to overturn the density findings.
- Single model. No multiple-comparison correction. The QA experiment uses only 8 passages.

**Two conclusions in this work were overturned by its own later experiments** — a mechanistic
explanation for why bold type performs worse, and the exclusivity of the original headline claim
("legibility, *not* capacity"). Both revisions, their pre-registered criteria, and the superseded
wording are retained in full. The observations never changed; the explanations did.

## Reproducibility

Code, data, and pre-registration are public. Every number in the report is recomputable from
`results/*.jsonl` via `experiments/analyze_*.py`. Pre-registration timestamps precede every
corresponding experiment and are verifiable in the git history.
