# Optical Context Compression Is Bounded by Three Constraints: Glyph Legibility, Recognition Capacity, and Decoder Output Length

> Draft. Pre-registration: `docs/研究方案.md`, committed before every experiment;
> timestamps are verifiable in the git history.
>
> **The title and headline claim of this report were revised once, by this project's own
> later experiments.** The original claim was "the bottleneck is the minimum legible glyph
> size, **not** encoder capacity." That claim holds for Chinese, but its *exclusivity* was
> overturned by the English control in RQ2b: when glyphs are perfectly legible, recognition
> capacity binds anyway. The revision and its evidence are in §3.8.

---

## Abstract

DeepSeek proposes carrying long contexts as images to sidestep the quadratic cost of attention;
subsequent work questions the approach, reporting that it "performs comparably to truncation."
The two reach opposing conclusions, but neither answers a more basic question: **what causes the
accuracy to fall?**

This report answers that question with variable-decoupling experiments, yielding six results.

1. **The accuracy loss has three independent causes, not one.**
   ① **Glyph legibility** — under a zero-compression control (ratio 0.98×, ample token budget),
   Chinese at small font sizes still shows 82% character error rate. **Nothing was squeezed, and
   it still cannot be read.**
   ② **Recognition capacity** — English at size 12 is perfectly legible (CER 0.0015 at 800
   characters), yet filling the same canvas at the same font size with 12,227 characters raises
   CER to 0.408. **Glyph size is unchanged while accuracy collapses: this is capacity, not
   legibility.**
   ③ **Decoder output length** — `max_position_embeddings` is 8192. As font size shrinks
   further, the canvas holds more text than the decoder can emit, and the constraint moves to
   the decoding side.
   **Which binds first depends on the writing system**: Chinese has many complex glyph classes
   and hits ①; Latin has only a few dozen and remains crisp at small sizes, so it hits ②.
   This attribution was checked by a dedicated position control (RQ12, 320 inferences):
   **the text's position on the canvas explains only 4.1% of the gap; the remaining 95.9% is
   recognition capacity.**

2. Within the decoder's accuracy, the contribution of the **language prior decays monotonically
   with font size and reaches zero** once the size is sufficient. At size 22, real text and a
   fully random string over the same character multiset are recognized equally well
   (difference −0.003). The model reads glyphs, not meaning.

3. **Enlarging the character set to raise information per glyph does not work.** The dominant
   cause of failure is "the model has not seen this glyph" (main-effect ratio 6.96), not stroke
   count. The reliably recognized symbol set measures only ~1,400 glyphs (10.5 bits/glyph),
   *below* the ~12 bits of common Chinese characters.

4. On **question answering**, optical compression significantly outperforms truncation
   (paired t = 4.3–6.2). **This agrees with, rather than contradicts, the existing critique** —
   that work also explicitly reports that "all compression methods outperform truncation for
   factual recall," and its "vision ≈ truncation" conclusion is **specific to language
   modeling**. This report is therefore an independent replication of its factual-recall result.
   What differs is the **baseline family**: that work compares against representation-space
   methods (mean pooling, a learned hierarchical encoder), whereas this report compares against
   text-space methods (summarization, truncation). The two are not interchangeable.

5. **An independent methodological result**: the LLM judge used here scores an answer "correct"
   86% of the time when handed a **completely empty document**. It is not reading the material;
   it is answering from its own knowledge. More notably, **writing "use only the material" and
   "if the material is empty, always output 0" explicitly into the prompt moved the error rate
   only from 86% to 72%.** Prompt-level fixes are largely ineffective. The defect produces no
   visible symptom and systematically favors methods that produce fluent text.

6. **Measured delivery ceiling**: on a 1024×1024 canvas with 256 vision tokens, English peaks at
   ~21,000 bits (83 bits/vision token) and Chinese at ~14,700 bits (57 bits/token). This ceiling
   cannot be raised by font or weight (13 fonts × 20 passages, 600 inferences, none met the
   threshold); layout parameters can rescue a poor configuration but likewise cannot raise the
   ceiling (§3.9). **The near-lossless ceiling is much lower**: English at size 12 holds 2,000
   characters at CER 0.0033, but 4,000 characters already degrades to 0.1478.

**The revision history of this report's headline claim is itself part of the results.** The
original claim was "the density ceiling is set by the minimum legible glyph size, **not** by
channel capacity." It holds for Chinese, but its **exclusivity** was overturned by the English
control in RQ2b: capacity binds even when glyphs are perfectly legible. Separately, this
report's mechanistic explanation for "why bold type is worse" was falsified once by RQ9
(one-directional revised to two-directional). Both revisions, their evidence, and the superseded
wording are retained in full; see §3.3 and §3.8.

---

## 1. Background and Problem

### 1.1 Optical context compression

Transformer attention cost grows quadratically with sequence length, which rapidly makes long
contexts unaffordable. DeepSeek-OCR
([arXiv 2510.18234](https://arxiv.org/abs/2510.18234)) proposes an unusual detour:
**render the text into an image and let a vision encoder compress it.**

The rationale is the high information density of vision tokens. A full page of text costs
thousands of text tokens but only hundreds of vision tokens after encoding. The pipeline:

```
document image (512² ~ 1280²)
  → SAM-base, windowed attention        4096 patch tokens
  → 2 conv layers, 16× downsampling      256 tokens
  → CLIP-large, global attention
  → DeepSeek-3B-MoE decoder  →  text
```

The original paper reports 97% OCR accuracy below 10× compression, falling to ~60% at 20×.

![Pipeline and the three constraints](../figures/fig0_pipeline_en.svg)

**Figure 0.** The full path of text through the pipeline, and where each of the three
constraints binds. Red boxes are this report's three attributions; dashed lines point to
the stage each one acts on.

**One premise must be made explicit**: the model's input is an image, not text. To use it for
compressing a textual context, one must render that text oneself — **and this step is outside
the scope of the original paper.** Rendering choices (font, size, leading, layout) therefore
become a set of free parameters whose values directly determine the outcome. All of the work in
this report lives in that layer.

### 1.2 The opposing conclusion

*Optical Context Compression Is Just (Bad) Autoencoding*
(Lee, Yang, Berg-Kirkpatrick, [arXiv 2512.03643](https://arxiv.org/abs/2512.03643))
questions the approach. **Its conclusions are stated per task, and any restatement must preserve
those qualifiers:**

```
Reconstruction    direct methods match or surpass vision at every compression ratio
Language modeling vision is comparable to truncation, and loses to the hierarchical
                  encoder at every compression ratio
Factual recall    all compression methods outperform truncation,
                  but vision never surpasses the best direct baseline
```

It further notes that rendering to pixels discards representations the model has already
learned.

**The impasse is therefore not about who is right, but that the two are not measuring the same
thing**: one reports reconstruction accuracy at high compression ratios, the other reports that
cheaper alternatives exist in representation space.

### 1.3 The question neither answers

The disagreement is not only in conclusions but in what is being measured:

```
DeepSeek-OCR       compression ratio vs. OCR accuracy — how faithfully it is restored
Bad Autoencoding   reconstruction quality and language modeling — how good it is as an autoencoder
```

**Both report how much accuracy falls; neither answers why it falls.** For deciding whether to
invest further in this direction, the latter is decisive:

```
If the bottleneck is encoder capacity     → bigger encoder, tune the ratio: an engineering problem
If it is the physical legibility of glyphs → independent of the encoder, bounded by rendering
                                             physics; limited room for tuning
If it is the decoder's language prior      → the optical channel carries semantics, not glyphs,
                                             so using it for arbitrary data does not hold
```

These three attributions imply completely different next actions, and existing work cannot
distinguish them, because font size, information content, and compression ratio are measured
together: raising the compression ratio necessarily shrinks the type, and the two effects cannot
be separated.

**This report initially assumed the answer was one of the three. The measurements show the first
two coexist, each with its own binding regime**, plus a third constraint (decoder output length)
that appears at extreme density. See §3.8.

### 1.4 Approach

**Decouple the confounded variables and measure each in isolation.**

```
Fix information content, vary font size    → isolate the "cannot see it" effect (§3.1)
Fix font size, vary information content    → isolate the "does not fit" effect (§3.1)
Identical character multiset and frequency,
  vary only linguistic structure           → isolate the language prior (§3.4)
2×2 over character frequency × glyph complexity
                                           → separate "never seen" from "many strokes" (§3.5)
Fix text and content volume, vary resolution tier
                                           → isolate the tier's own effect (§3.7)
Fix everything else, vary font and weight  → test whether typography raises the ceiling (§3.2, §3.3)
Fix glyph legibility, vary characters on canvas
                                           → isolate the capacity effect (§3.8)
Fix everything else, vary layout parameters one at a time
                                           → test whether layout raises the ceiling (§3.9)
```

The pivotal step is the **zero-compression control**: place very little text on a full canvas so
that the compression ratio approaches 1 and the token budget is more than ample. If small type
still collapses there, the "it did not fit" explanation is eliminated outright.

Every hypothesis and falsification criterion was written into `docs/研究方案.md` and committed
before the corresponding experiment ran; timestamps are verifiable in git. This report also
documents where that pre-registration discipline was not fully honored — see §4.1.

---

## 2. Method

### 2.1 Materials

```
Model     DeepSeek-OCR, _attn_implementation="eager", eval_mode=True
Hardware  RTX 4090 24GB
Corpus    20 passages of real Chinese prose, 1828–2999 characters each
          Composition: Wikipedia 8 / open-source book chapters 6 / GitHub Chinese discussions 6
          Gate: ≥60% Chinese characters, ≤1 URL; build script open and reproducible
          Contains no model-generated text
Seed      20260729
```

**Why no generated text**: the redundancy structure of generated text differs markedly from real
text and would bias compression results optimistically.

### 2.2 Metrics

```
CER           character error rate; Levenshtein distance over reference length, clamped to [0,1]
length_ratio  output length over reference length; not clamped
              Necessary because CER clamps at 1.0, so "repetition hallucination" and
              "total failure" score identically; the two differ in kind and must be separable
QA accuracy   scored by a judge model, see §2.3
```

### 2.3 Judge reliability audit

QA accuracy is decided by an LLM judge, so the judge itself must be tested first.
**This section is an independent methodological result**: a great deal of LLM-as-judge
evaluation work never checks whether the judge is actually reading the material.

**Probe design.** Give the judge the same questions and substitute only the material, then watch
how its verdicts change. If it is genuinely reading the material, only the "full" condition
should score 1:

```
Full        the original passage             should score 1
Empty       the empty string                 must score 0 — nothing there, nothing to judge from
Garbled     60% of characters replaced       should score 0 — has content but is not prose
Unrelated   a different passage's text       must score 0 — fluent Chinese, but about something else
```

6 passages × 6 questions × 4 materials × 2 prompt versions = 288 graded decisions, all persisted
to `results/judge_grounding.jsonl` via `experiments/audit_judge_grounding.py`.

**Results:**

| Material | Initial prompt | Revised prompt |
|---|---|---|
| Full | 36/36 (100%) | 36/36 (100%) |
| **Empty** | **31/36 (86%)** | **26/36 (72%)** |
| Garbled | 3/36 (8%) | 12/36 (33%) |
| Unrelated | 0/36 (0%) | 0/36 (0%) |

Malformed returns: 0/288 (0.00%), so the `startswith("1")` parsing convention introduces no
additional error.
![Judge audit](../figures/fig4_judge_en.svg)

**Figure 4.** The Empty, Garbled, and Unrelated conditions should all read 0.
**On empty material the initial prompt scores 86% and the revised prompt still scores 72%** —
prompt-level fixes are largely ineffective.


**Three readings:**

- **The judge scores "correct" on empty material 86% of the time.** It is not reading the
  material; it is answering the question from its own knowledge. A representative case: material
  empty, question "In which year did Lu Xun found the Woodcut Workshop in Shanghai? Reference
  answer: 1931," judge outputs `1`.

- **Prompt-level fixes are largely ineffective.** The revised prompt states four explicit rules
  including "look only at the material; anything you happen to know does not count" and "when
  the material is empty, always output 0." The empty-material error rate moved only from 86% to
  72%. **Writing "be grounded in the material" into the prompt does not make the model ground
  itself in the material.**

- **The failure is specific to missing information, not general carelessness.** Under the
  "unrelated" condition both prompt versions score 0% — given fluent text about a different
  subject, the judge correctly determines the answer is not in it. The difference: unrelated
  material gives it something to check against and fail; empty material gives it nothing, so it
  falls back on itself.

**Consequences for the V1 conclusions:**

```
Absolute values  Untrustworthy. The judge lifts every method toward the ceiling of
                 "answerable from prior knowledge," so all cell accuracies are inflated.
Method ordering  Still valid, and conservative. The same judge and the same questions are
                 applied to all three methods, so the bias acts in the same direction on all
                 three, compressing rather than amplifying differences between methods.
                 The measured differences are therefore a lower bound on the true ones.
```

Complete V1 results under both judge versions are retained side by side
(`v1_round1_oldjudge.jsonl` and `v1_qa_compare.jsonl`), and **the method ordering is identical
at all four budgets.** Cell-by-cell change:

| Budget | Optical | Summary | Truncation |
|---|---|---|---|
| 64 | −0.031 | 0.000 | 0.000 |
| 100 | −0.031 | **−0.094** | 0.000 |
| 256 | +0.031 | **−0.125** | 0.000 |
| 400 | +0.054 | +0.031 | −0.062 |

**Summarization loses the most**; optical and truncation barely move. This matches the mechanism
above: summarization produces fluent, complete-looking text and is the easiest to pass off to a
judge that is not reading the material, whereas truncation produces visibly incomplete fragments
and optical produces text with character errors — both harder to fool the judge with, so their
inflation was limited to begin with.

The consequence is that optical's advantage over summarization **widens** after the fix: the
binomial z at budget 256 rises from +1.17 to +2.59. **That is, a judge that fails at grounding
systematically favors methods that produce fluent text.** This direction of bias applies to any
evaluation comparing lossy compression against summarization-style compression.

---

## 3. Results

### 3.1 Attributing the bottleneck (RQ1 / exp0)

```
S effect (information fixed, CER swing across font sizes)      = 0.777
N effect (font size fixed, CER swing across information volume) = 0.341
Ratio 2.3  →  judged resolution-limited
```

Zero-compression control (200 characters on a full canvas, compression ratio 0.98×):

| Font size | 7 | 9 | 12 | 16 | 22 |
|---|---|---|---|---|---|
| CER | 0.818 | 0.453 | 0.412 | 0.232 | 0.229 |

**Under conditions where "it did not fit" cannot possibly apply, small type still collapses.**

**Failure mode**: when the model cannot resolve the glyphs it does not misread them — it falls
into repetition. Hallucination counts decrease monotonically with size: 13 cases at size 7,
11 at 9, 5 at 12, and 2 each at 16 and 22.

> **Scope limit added after RQ2b.** The S/N ratio of 2.3 was measured at a *low density*
> (200 characters). At low density capacity does not bind, so S naturally dominates.
> **This ratio does not extrapolate to a filled canvas.** See §3.8.

### 3.2 Can font and weight raise the ceiling? (RQ8)

**This section is a counterexample test against this report's own core claim.** If "the
bottleneck is the minimum legible glyph size" holds, an obvious rebuttal is: just use a heavier
typeface. If that worked, the density ceiling could be raised by typography, and this report's
claim that "what remains is parameter tuning, not invention" would not hold.

4 fonts × 3 sizes × 20 passages = 240 inferences, everything else fixed. Sample size was fixed
at 20 passages (the entire corpus) and pre-registered before running, with no additions
regardless of outcome.

CER:

| Font | S=12 | S=16 | S=22 |
|---|---|---|---|
| Sans Regular (baseline) | 0.282 | 0.090 | 0.064 |
| Serif Regular | 0.216 | 0.106 | 0.058 |
| Sans Bold | 0.442 | 0.100 | 0.038 |
| Serif Bold | 0.486 | 0.106 | 0.049 |

In paired comparisons against the baseline, all 9 contrasts failed the pre-registered threshold
(CER lower by ≥0.05 with t ≥ 2, or effective_chars higher by ≥5% with t ≥ 2). The closest was
Serif Regular at size 12 (ΔCER −0.066, but t = −0.67).

**Bold makes small type significantly worse, not better.** Sans Bold at size 12 has CER 0.160
above baseline; Serif Bold 0.204 above.

> **An earlier draft of this paragraph explained the mechanism as "bold fills in the counters
> between strokes." That explanation was falsified by RQ9.** The correct mechanism is
> two-directional; see §3.3. Only the observation is retained here, not the explanation.

At size 22, bold is slightly better (−0.026) but likewise not significant, indicating that once
resolution is sufficient, weight is no longer a limiting factor.

**A design element that did not engage**: this experiment also intended to test the density cost
of "bold is wider, so it fits less," but 800 characters never overflowed the 1024 canvas for any
of the four fonts at any of the three sizes (chars_rendered was uniformly 800), so the density
dimension was never actually exercised. Retested near the capacity limit, bold's disadvantage
should be larger.

**Scope of conclusion**: this experiment covers only font and weight — not leading, letter
spacing, columns, margins, or prompt variants. See §4.

### 3.3 The weight axis: a mechanistic explanation falsified by its own follow-up (RQ9)

RQ8 had only two weights (Regular/Bold), too sparse a sampling, and the mechanism it proposed
went untested. This section spreads weight across six steps and adds two typeface styles
(Kai and Ming). 9 fonts × 2 sizes × 20 passages = 360 inferences, sample size fixed and
pre-registered before running.

**The pre-registered H9a was a falsifiable prediction**: if "bold fills in the counters" holds,
then at small sizes CER should rise **monotonically** with weight, and weights lighter than
Regular (Thin/Light) should **outperform** Regular.

Measured:

| Size | Thin | Light | Regular | Medium | Bold | Black |
|---|---|---|---|---|---|---|
| 12 | 0.323 | **0.275** | 0.282 | 0.324 | 0.442 | 0.553 |
| 16 | 0.150 | **0.059** | 0.090 | 0.085 | 0.100 | 0.091 |

**Neither prediction holds.** The curve is not monotonic but U-shaped: Thin is *worse* than
Regular (ΔCER +0.041 at size 12), and Light is statistically indistinguishable from Regular
(ΔCER −0.007, t = −0.07).

![The weight curve](../figures/fig3_weight_en.svg)

**Figure 3.** The dashed line is the pre-registered H9a prediction (monotonic rise with
weight); the solid lines are what was measured. **The curve is U-shaped and both ends lose
information**, and the Regular baseline already sits at the optimum.

**H9a is falsified.** The correct mechanism is two-directional:

```
Too heavy  the counters inside the glyph fill in and it becomes an ink blob  — the end RQ8 saw
Too light  the strokes themselves fall below a pixel, breaking up and vanishing — the other end
Both ends lose information; an optimum weight exists between them.
```

**The failure modes differ at the two ends, which is independent evidence for a two-directional
mechanism:**

| Font | Thin | Light | Regular | Medium | Bold | Black | Ming |
|---|---|---|---|---|---|---|---|
| Repetition hallucination @ size 12 | 15% | 20% | 15% | 20% | 35% | 35% | 65% |

The heavy end fails mainly by **collapse** (falling into repetition), with hallucination rate
rising with weight. The light end shows no rise in hallucination (Thin is 15%, same as Regular)
yet higher CER — meaning it fails by **misreading characters**, not by collapsing.
**The same CER number conceals two different ways of being wrong.**

**Practical consequence for this report's conclusions**: the conclusion itself is unchanged; the
explanation had to be rewritten. All 16 paired comparisons against baseline failed the
pre-registered threshold, and Noto Sans Regular already sits in the optimal region of that
U-shaped curve — **the baseline was not an arbitrary choice; it happens to already be optimal,
which is why there is no gain available.**

**Typeface style axis**: Ming at size 12 has CER 0.889 (baseline 0.282) with a 65% hallucination
rate; Kai is at 0.528. Ming's horizontal strokes are extremely thin and vanish before the
verticals at small sizes, consistent in direction with the pre-registered H9b. Both recover at
size 16 (0.236 / 0.070).

**A validation of the criterion design**: Sans Medium at size 16 reaches t = −2.84 (significant)
but with an effect size of only 0.5%, failing the pre-registered 5% threshold. **Reading the
p-value alone would have manufactured a false "finding" here.** Requiring both effect size and
t-value to clear thresholds is precisely what stops results like this.

**Replication check**: RQ8 and RQ9 share 6 overlapping cells (Sans Regular / Serif Regular /
Sans Bold × sizes 12 and 16). CER agreed **to four decimal places** across the two independent
runs, confirming there is no hidden nondeterminism in the pipeline at temperature 0.

### 3.4 The contribution of the language prior (RQ3)

Three conditions with **strictly identical character multisets**, differing only in linguistic
structure (asserted in code): A original text / B shuffled 3-character blocks / C fully
randomized character pool.

Overall: `C − A = +0.138`, `t = 2.19`, `95% CI [+0.015, +0.260]`, n = 132.

By font size (after excluding hallucinated samples):

| Size | 12 | 16 | 22 |
|---|---|---|---|
| C − A | +0.205 | +0.142 | −0.003 |
| Significance | significant | marginal | not significant |

**At size 22 the three conditions nearly coincide** (A 0.064 / B 0.048 / C 0.061).
Real text and a fully random string over the same characters are recognized equally well,
which means the model is reading glyph shapes, not meaning.

### 3.5 The ceiling on character-set size (RQ5b)

A 2×2 design; the ink-pixel distributions of the frequency and complexity factors were
intersected to keep them comparable.

| Size 22 | Simple glyphs | Complex glyphs |
|---|---|---|
| Common characters | 0.122 | 0.325 |
| Rare characters | 0.996 | 0.998 |

```
Frequency main effect   +0.658   t = 15.54   highly significant
Complexity main effect  +0.095   t =  0.90   not significant
Ratio 6.96
```

Rare characters remain at CER 0.996 even at size 22 — **not illegible, but unrecognized;
enlarging does not help.** A vocabulary round-trip test rules out "cannot be emitted" (rare
characters all round-trip intact) and measures their output token cost at 1.4–1.7× that of
common characters.

Measured size of the usable symbol set:

| Threshold | Symbols | Bits/glyph |
|---|---|---|
| Appears ≥3 times in corpus | 1420 | 10.5 |
| Appears ≥5 times in corpus | 1086 | 10.1 |
| Reference: common Chinese characters | ~4000 | 12.0 |
| Reference: all CJK | ~100000 | 16.6 |

**The pre-registered prediction** was an information gain of 1.38× against a density loss of
1.89× if font size had to rise from 16 to 22 — a net effect of 0.73, i.e. a net loss.
**The measurement agrees in direction, and the loss is larger than predicted.**

### 3.6 Method comparison on question answering (V1)

> Figures in this section come from the **revised judge** (§2.3). Figures under the initial
> judge are retained in `results/v1_round1_oldjudge.jsonl`; the comparison is at the end of §2.3.

Factual-question accuracy, 8 passages × 4 questions = 32 graded decisions per cell:

| Budget | Optical | Summary | Truncation |
|---|---|---|---|
| 64 | 0.594 | 0.375 | 0.188 |
| 100 | 0.688 | 0.375 | 0.219 |
| 256 | **0.844** | 0.562 | 0.375 |
| 400 | 0.375 | 0.781 | 0.438 |

**Significance is reported under two tests side by side**, because they assume different data
structures:

```
Binomial-approx z  treats the 32 decisions per cell as independent Bernoulli trials
                   Optimistic — the decisions cluster within 8 passages, so the effective
                   sample size is below 32
Paired t           takes the passage as the unit (n=8), differencing two methods'
                   accuracy within the same passage
                   The sampling unit is the passage, not the question, so this is the
                   correct test
```

| | vs Summary (z / t) | vs Truncation (z / t) |
|---|---|---|
| @64 | +1.79 / **+2.50** | +3.66 / **+6.18** |
| @100 | +2.64 / +2.12 | +4.27 / **+4.25** |
| @256 | +2.59 / **+2.83** | +4.38 / **+4.71** |
| @400 | −3.61 / **−2.39** | −0.51 / −0.37 |

Bold indicates p < 0.05 at df = 7 (|t| ≥ 2.36).

**Two points must be stated:**

- **The advantage over truncation is very strong under both tests (t = 4.25–6.18).**
  **This result replicates rather than refutes the existing critique** — that work likewise
  reports "all compression methods outperform truncation for factual recall." Its
  "vision ≈ truncation" claim applies only to language modeling, which this report did not test
  and therefore cannot refute. This report's contribution is decomposing the causes of the
  phenomenon (§3.8), not overturning their conclusion.
- **The advantage over summarization is weaker and unstable**: at budget 100 it is significant
  under the binomial z (+2.64) but not under the paired t (+2.12). **The paired t governs, so
  optical should not be claimed superior to summarization at budget 100.** The disagreement
  itself demonstrates that treating clustered decisions as independent trials overstates
  significance.

An anomaly appears at budget 400 (optical halves while summarization rises); see §3.7.

### 3.7 The resolution-tier anomaly (RQ6)

**The problem**: QA accuracy at budget 400 (1280 canvas) is half that at budget 256 (1024
canvas), despite a lower compression ratio and more content fitting. Is the tier itself at
fault, or something else?

**Design**: run identical text at different tiers so content volume is controlled. Short text
(L = 600, fits at all four tiers) shows the overall trend; long text (L = 2000) targets the
anomalous region directly.

| Text length | Canvas | Vision tokens | n | CER | Canvas fill |
|---|---|---|---|---|---|
| 600 | 512 | 64 | 20 | 0.032 | 0.703 |
| 600 | 640 | 100 | 20 | 0.040 | 0.450 |
| 600 | 1024 | 256 | 20 | 0.085 | 0.176 |
| 600 | 1280 | 400 | 20 | 0.056 | 0.112 |
| 2000 | 1024 | 256 | 18 | 0.176 | 0.586 |
| 2000 | 1280 | 400 | 18 | 0.312 | 0.375 |

The pre-registered criterion was "1280's CER exceeds 1024's by ≥0.05 with t ≥ 2":

```
L=600    difference −0.029   t = −0.67   not significant (and in the opposite direction)
L=2000   difference +0.136   t = +1.08   not significant (large enough, but between-passage
                                          variance is too high)
```

**Two candidate explanations are ruled out:**

```
✗ The tier itself   With content volume controlled, 1280 vs 1024 is not significant
✗ Canvas fill rate  Correlation between fill rate and CER: Pearson r = +0.002, n = 116 — none
                    (an apparent "lower fill is worse" pattern at n=8 in the first round was
                     confirmed to be noise once the sample was enlarged)
✗ Judge bias        The anomaly persists under the revised judge
```

**Note the decoupling of CER from QA accuracy**: at L = 2000, 1280's character error rate is
only 0.136 above 1024's and not significant, yet QA accuracy falls from 0.844 to 0.375.
**The same character error rate, with errors in different places, has wildly different
consequences for question answering.** The remaining explanation is *error position* — if errors
concentrate on the named entities, numbers, and dates that questions ask about, a small number
of character errors can collapse QA entirely. This explanation is not yet verified; see §5.

### 3.8 The delivery ceiling: a headline claim overturned by its own follow-up (RQ2 / RQ2b)

**This section overturns the exclusivity of this report's original headline claim.**

#### 3.8.1 Motivation: Chinese and English hit the same height

RQ2 rendered Chinese and English with the same font and found two mutually inconsistent things:

| Size | 12 | 16 | 22 |
|---|---|---|---|
| English CER (800 chars each) | **0.0015** | 0.0004 | 0.0006 |
| Chinese CER (800 chars each) | 0.282 | 0.090 | 0.064 |

English is essentially error-free at size 12 — **glyph legibility does not bind for English at
all.** Latin has a few dozen glyph classes; Chinese must distinguish over fourteen hundred.

Yet English delivers only 3.7% more bits per canvas than Chinese (t = 0.31, not significant).
**If the bottleneck really were only legibility, English should have led by a wide margin. It
did not.**

#### 3.8.2 RQ2b: a criterion deliberately biased against this report

Two explanations and their criteria were pre-registered before running:

```
A  Glyph legibility  English's legibility floor is simply lower and we did not test small
                     enough type → shrinking further should keep raising delivered bits
B  Recognition capacity  A writing-system-independent information ceiling exists
                     → shrinking further should produce a plateau

Criterion: English's maximum over valid cells, versus its own size-16 value
      ≥20% higher and t ≥ 2  → explanation A; this report's original claim survives
      <10% higher, or n.s.   → explanation B; this report's original claim must be revised
```

**The criterion was deliberately set to protect the original claim** — as long as English can
keep rising, the original claim stands; only a failure to rise judges this report wrong. It was
set this way to avoid protecting one's own conclusion with a lenient test.

An exclusion rule was pre-registered simultaneously: `mean(length_ratio) < 0.75` marks a cell
as decoder-limited and excludes it from the comparison.

#### 3.8.3 Result: the criterion selects explanation B

English arm, long-form stream corpus, canvas filled, 20 samples per cell:

| Size | Chars rendered | CER | length_ratio | Delivered bits (zlib) | Verdict |
|---|---|---|---|---|---|
| 22 | 3553 | 0.001 | 1.00 | 10375 | valid |
| 16 | 6768 | 0.001 | 1.00 | 19756 | valid |
| **12** | 12227 | 0.408 | 1.22 | **21176** | valid (peak) |
| 9 | 23174 | 0.862 | 0.55 | 9347 | decoder-limited, excluded |
| 7 | 37465 | 0.930 | 0.08 | 7706 | decoder-limited, excluded |

```
zlib      peak 21176 vs size-16's 19756   +7.2%   paired t = +0.41
unigram   peak 32723 vs size-16's 30529   +7.2%   paired t = +0.41
Both bit estimators agree → +7.2% < 10% and not significant → explanation B
```

**Going from size 16 to size 12 buys English only 7% more delivered bits, not significant.
The rise has stopped.**

#### 3.8.4 The decisive control: same glyph size, only the character count changes

| Condition (all English, size 12, same font and rendering) | Chars rendered | CER |
|---|---|---|
| RQ2 arm A | 800 | **0.0015** |
| RQ2b canvas filled | 12227 | **0.408** |

**Glyph size is identical; only the number of characters on the canvas differs, and CER rises
by a factor of 270.** This is a capacity effect, not a legibility effect. The word "not" in
this report's original claim — "the bottleneck is the minimum legible glyph size, **not**
encoder capacity" — therefore does not hold.

![The capacity effect](../figures/fig1_capacity_en.svg)

**Figure 1.** Font size fixed at 12; only the character count changes. English (solid) stays
perfectly legible throughout, yet CER rises from 0.003 to 0.437 — **this is capacity, not
legibility.** Chinese (dashed, hollow) is contaminated by repetition collapse and is not
usable for inference under the pre-registered reliability gate; shown for contrast only.

#### 3.8.5 The revised statement

```
Original (superseded)  The bottleneck is the minimum legible glyph size, not encoder capacity
Revised                Glyph legibility and recognition capacity both constrain the result;
                       which binds first depends on the writing system.
                       At sufficiently small type, decoder output length becomes a third
                       constraint.
```

**The S/N ratio of 2.3 from exp0 requires a scope limit**: it was measured at a low density of
200 characters, where capacity does not bind and S naturally dominates. **It does not
extrapolate to a filled canvas.**

![Delivery ceiling](../figures/fig5_ceiling_en.svg)

**Figure 5.** Shrinking type further buys no additional delivered bits. English peaks at size
12; sizes 9 and 7 trigger the pre-registered decoder-limited exclusion rule (×).

#### 3.8.6 Measured ceilings

| Language | Peak size | Delivered bits/canvas | Bits/vision token |
|---|---|---|---|
| English | 12 | 21176 | **83** |
| Chinese | 22 | 14679 | **57** |

Chinese and English run into different walls (English into capacity, Chinese into legibility),
so their ceilings need not match — and measurably do not.

#### 3.8.7 Position accounts for 4% (RQ12)

The control in §3.8.4 carries a confound: 800 characters occupy only the top few lines, while
12,227 characters cover the whole canvas. If the model reads the upper part of an image better
than the lower part, that control would be measuring position rather than capacity.
**This alternative was measured separately; see §3.10.**

```
Position effect (800 chars fixed, position varied)  bottom − top = +0.0515
If a filled canvas had the per-position error rates measured above,
  predicted CER                                     0.0206
Observed CER when filled                            0.4367
→ Position explains 4.1%; recognition capacity 95.9%
```

**The capacity conclusion in §3.8 stands**, with a 4% correction recorded: of the 0.0015 → 0.408
difference reported in §3.8.4, about 4% comes from where the text sits on the canvas.

#### 3.8.8 A corpus confound in the Chinese arm (not comparable to RQ2)

RQ2b's Chinese long-form corpus was drawn from full Chinese Wikipedia articles and **contains a
large proportion of traditional characters**:

```
Short corpus (RQ2)    2406 unique characters,  2.1% outside the common set
Long corpus (RQ2b)    5410 unique characters, 12.4% outside the common set
```

Per §3.5, glyphs the model has not seen collapse its CER. Traditional characters approximate
rare characters for this model, so RQ2b's Chinese CER (0.565 at size 16) is far above RQ2's
(0.278). **The two corpora differ in difficulty and are not comparable. RQ2b's Chinese arm is
used only for its internal font-size curve; cross-language comparison uses RQ2's matched
corpora.**

### 3.9 Layout: it cannot raise the ceiling, but it can rescue a bad operating point (RQ10)

Single-factor design: one dimension changed at a time, everything else fixed at the baseline
(leading 1.2, margin 16, single column, prompt "Free OCR. "), 3000 characters, 20 passages.

**The primary metric is effective_chars, not CER**: larger leading and larger margins both fit
less text and therefore read more accurately, so CER alone would misread "fits less" as an
improvement.

At size 12, several configurations fit **exactly the same number of characters** (2787), so all
differences come from legibility:

| Configuration | Fits | CER | Collapses |
|---|---|---|---|
| margin_0 | 2787 | 0.974 | 11/20 |
| line_1.0 | 2787 | 0.948 | 8/20 |
| **baseline (1.2 / 16)** | 2787 | **0.655** | 4/20 |
| margin_48 | 2787 | 0.397 | 2/20 |
| **line_1.5** | 2787 | **0.221** | 1/20 |

Four configurations cleared the pre-registered threshold against the same-size baseline:

```
line_1.5   +129%  t = +5.51        margin_48  +76%  t = +2.81
line_2.0    +86%  t = +2.90        prompt_md  +54%  t = +2.10
```

**Under the pre-registered criterion H10 holds: the claim that "layout offers limited room" does
not stand.** Changing leading from 1.2 to 1.5 moves CER from 0.655 to 0.221 at no density cost.

**A post-hoc analysis must be reported alongside (not pre-registered)**: the comparison above is
against the *same-size* baseline, and size 12 with a filled canvas is a poor operating point to
begin with. Against the **best previously known configuration** (baseline at size 16,
effective_chars 2093):

| Configuration | effective_chars | vs. best | paired t |
|---|---|---|---|
| prompt_plain @16 | 2307 | +10.2% | +0.72 |
| line_1.5 @12 | 2211 | +5.6% | +0.41 |
| baseline @16 | 2093 | — | — |

**The ceiling barely moves.** The +129% is a rescue of a poor operating point back to roughly
where size 16 already was. This post-hoc analysis is not used to offset the pre-registered
conclusion; both are reported.

**Two negative findings**: two columns at size 16 gives CER 0.879 with a 50% collapse rate — the
model cannot follow a two-column reading order. Prompt effects are directionally unstable
(`prompt_md` is +54% at size 12 but −39% at size 16); **that inconsistency means it is not a
robust effect and should not be treated as a usable optimization.**

**Consequence for every earlier experiment in this report**: exp0, RQ3, RQ5b, RQ6, RQ8, RQ9, and
V1 **all used leading 1.2**, now known to be suboptimal at high density. Their reported
**absolute CERs are therefore inflated.** Comparisons within each experiment are unaffected,
since leading was constant within each.

### 3.10 The position control: patching a hole in this report's own conclusion (RQ12)

**This section tests a conclusion this report had just reached.** It was proposed and
pre-registered by the author.

**Two mutually independent arms squeeze the same question from opposite directions:**

```
Arm A  800 characters fixed, position varied (top / middle / bottom)  → position is the only variable
Arm B  anchored at top, character count varied                        → count is the only variable
If A shows no effect while B does, the capacity explanation is doubly confirmed.
```

Implemented by adding a `y_offset` parameter to the renderer (default 0, so no existing
experiment's behavior changes) that shifts the whole text block vertically. 20 samples per
language, 320 inferences total.

**English arm (clean data, 0/20 hallucinations):**

| Arm A position | Top | Middle | Bottom |
|---|---|---|---|
| CER | 0.0031 | 0.0043 | 0.0545 |

| Arm B characters | 800 | 2000 | 4000 | 8000 | 12241 |
|---|---|---|---|---|---|
| CER | 0.0031 | 0.0033 | **0.1478** | 0.2130 | 0.4367 |

```
Position:  bottom − top = +0.0515   paired t = +1.03   n = 20
Decomposition: position model predicts a filled-canvas CER of 0.0206; observed 0.4367
               → position explains 4.1%, recognition capacity 95.9%
```

**Conclusion: §3.8's capacity claim stands.** The position effect is real but an order of
magnitude smaller.

**A by-product — the near-lossless capacity ceiling**: English at size 12 on a 1024 canvas holds
**2,000 characters at CER 0.0033, but 4,000 characters already reaches 0.1478.** The knee lies
between 2,000 and 4,000. This is a far more precise and directly actionable figure than
"it collapses when full."

#### 3.10.1 A gap in the pre-registered criterion (recorded as-is, not retrofitted)

The pre-registration read:
```
difference ≥ 0.05 and t ≥ 2  → position effect is real
difference < 0.05            → position effect is negligible
```
The measurement is **0.0515 (clears the effect-size threshold) with t = 1.03 (fails the
significance threshold)** — **neither branch covers this cell. This is a defect in the
pre-registration itself.**

Honest statement: **the position effect is neither established nor ruled out.** The point
estimate sits exactly on the threshold and is indistinguishable from noise at n = 20. Even
crediting the point estimate in full, however, it explains only 4%, so §3.8's conclusion is
unaffected.

#### 3.10.2 The Chinese arm failed, due to an incorrect judgment in this report's own pre-registration

The Chinese arm was dominated by repetition collapse and **cannot support any criterion**:

| Chinese arm A | Top | Middle | Bottom |
|---|---|---|---|
| CER | 0.626 | 0.323 | 0.416 |
| length_ratio | 3.33 | 2.38 | 2.98 |
| Repetition hallucination | 9/20 | 4/20 | 7/20 |

A `length_ratio` of 2.4–3.3 means the model emitted three times the reference length. Once CER
clamps at 1.0, collapse and misreading score identically, and the position and capacity signals
are entirely drowned out.

**The root cause is traditional characters** (§3.8.8). At the same size 12 and 800 characters:

```
Curated short corpus (RQ2)          CER 0.282
Long-form corpus with traditional (RQ12)  CER 0.626
```

**This report's RQ12 pre-registration stated that "the confound does not affect the conclusion,
since all comparisons are made within the same corpus." That judgment was wrong.** Traditional
characters do not merely raise the overall level; they push Chinese into a collapse regime where
no independent variable can produce a measurable effect.

The analysis script now carries a reliability gate: when a language's mean `length_ratio` exceeds
1.5 or its hallucination rate exceeds 25%, it is flagged "not usable for any criterion" rather
than emitting a normal-looking verdict.

**This does not affect §3.8's conclusion** — the control in §3.8.4 is an English comparison, and
the English arm answered it cleanly. The Chinese arm was supplementary.

#### 3.10.3 The Chinese rerun (RQ12b): still unusable, but for a different reason

The Chinese arm was rerun on a new corpus — forced simplified, quality-gated, with zero window
overlap (160 inferences). **The traditional-character problem is solved, but the arm still fails
the reliability gate**, now for a different reason:

| Position | Mean CER | Median CER | Mean lr | Median lr | Collapses | Max lr |
|---|---|---|---|---|---|---|
| Top | 0.353 | 0.081 | 2.64 | 1.00 | 5/20 | 16.4 |
| Middle | 0.336 | 0.054 | 3.12 | 0.99 | 5/20 | 15.4 |
| Bottom | 0.173 | 0.060 | 0.99 | 0.99 | **0/20** | 1.3 |

**All medians are normal (lr ≈ 1.0); the means are dragged up by a few extreme collapses.**
This differs from the first round, which collapsed across the board (median lr above 2.4);
this round 25% of samples collapse.

**An observation worth recording that could not be cleanly measured**: the bottom condition
shows **zero collapses across 20 samples**, while top and middle collapse 5 each, and the
collapsing sample IDs barely overlap (top [3,5,6,15,16], middle [0,2,3,17,18]) — so it is not
that certain passages are inherently hard. After excluding collapsed samples, CER is in fact
slightly *higher* at the bottom (0.139 / 0.115 / 0.173), meaning **position affects "whether it
collapses" in the opposite direction from how it affects "how accurately it reads."** This
report cannot quantify the phenomenon cleanly under 25% contamination; it is recorded as an
observation, not a conclusion.

#### 3.10.4 A design defect: the bottom condition systematically renders less

While checking the above, a defect in this experiment was found that **affects both the English
and Chinese arms**:

```
Position   English chars rendered   Chinese chars rendered   (target 800 for both)
Top                 799.9                    799.9
Middle              799.9                    799.9
Bottom              698.9                    749.3          ← 20/20 render short
```

**Cause**: the bottom offset was computed as "usable height − ink height," but ink height
excludes the leading above and below the text; the renderer's wrapping condition is
`y + line_height <= max_y`, so the last line does not fit and roughly one line is lost.

**The effect on the English conclusion is quantifiable and negligible:**

```
Slope of the English arm-B curve here  (0.0033−0.0031)/(2000−800) = 1.6e-7 CER/char
Bottom renders 101 characters fewer; predicted CER difference     0.000016
Measured position effect                                          0.0515
→ The measured effect is 3270× the magnitude of the confound
```

Moreover the confound's direction **makes the bottom look better** (less text is easier to
read), while the bottom measured *worse* — so the true position penalty can only be larger than
0.0515. The direction is conservative and **§3.10's English conclusion is unaffected.**

**For Chinese the effect is not negligible**: the Chinese CER curve is not flat in this range
(0.353 at 800 characters, 0.724 at 2000), so 51 fewer characters predicts a CER difference of
0.0157 — nearly a thousand times the English figure and comparable to the real effects.
**This is a second, independent reason the Chinese arm is unusable.**

**Fixed**: `offset_for()` now binary-searches the largest offset that still renders the same
character count as offset 0, rather than relying on ink height, so it cannot be broken again by
changes to leading or margin. **The fix postdates the data in this section, so these data still
carry the defect; this is stated as-is.**

---

## 4. Limitations

The defects listed here were found and retained by the author, without concealment,
ordered by severity, worst first.

### 4.1 Optional stopping (most severe)

**Some experiments added samples after seeing non-significant results, which inflates the
false-positive rate.**

```
RQ3   first round n=75  not significant → extended to n=132 → significant
RQ6   first round n=8   not significant → extended to n≈20  → still not significant
```

No power analysis was done beforehand and no sample size was fixed; the practice was "keep
adding samples while it is not significant." This is uncontrolled multiple testing: each
extension gives the result another chance to cross the significance threshold.

**The "significant" result for RQ3 in §3.4 must therefore be discounted.** Its nominal p-value
is uncorrected, the true Type I error rate exceeds 0.05, and no accurate correction can be
given.

**RQ3's stratified conclusion is unaffected**, because it rests on the pattern of the effect
decaying monotonically to zero rather than on a single p-value: at size 22 the difference is
−0.003, which cannot be read as "an effect that was missed" under even the loosest standard.

RQ8 was designed after this problem was recognized. **Its sample size was fixed at 20 passages
and pre-registered before running, with no additions regardless of outcome.** Its conclusions
are free of optional stopping. Every experiment from RQ8 onward follows this discipline.

### 4.2 The judge does not actually read the material

See §2.3. The empty-material error rate is 86% under the initial prompt and 72% under the
revised one.

**This makes every absolute QA accuracy figure in this report untrustworthy.** Only the ordering
between methods can be claimed, and that ordering is conservative (the bias acts in the same
direction on all methods, compressing rather than amplifying differences).
**Readers should not cite any single accuracy figure from this report.**

**The garbled condition is not a clean negative control**: 60% of characters were replaced, so
40% of the original survives; this report cannot separate how much of the "33% garbled hit rate"
is genuine misjudgment versus the answer happening to survive. The empty and unrelated
conditions are clean, and the reading rests on them.

### 4.3 No multiple-comparison correction

This report makes many comparisons (9 in RQ8, 8 in V1, 2 in RQ6, and others), all judged against
single-comparison thresholds, **without controlling the family-wise error rate.** The
pre-registered criteria require both an effect-size threshold **and** a t threshold, which
suppresses false positives to some degree, but this is not equivalent to a formal correction.

### 4.4 Coverage gaps

```
· Typography: font and weight are covered (RQ8/RQ9, 600 inferences), as are leading, margin,
  columns, and prompt (RQ10, 360 inferences). **Letter spacing remains untested** — the current
  renderer does not support it, and adding it would require changing rendering code, breaking
  comparability with every earlier experiment.

· **The claim that "layout offers limited room" was overturned by RQ10** (§3.9): leading
  1.2 → 1.5 raises effective_chars by 129% at size 12. Every earlier statement in this report
  that relied on that claim has been rewritten.

· **One mechanistic explanation in this report was falsified by its own follow-up**: RQ8 observed
  that bold performs worse and the draft explained it as "bold fills in the counters," predicting
  that lighter weights should be better. After RQ9 spread weight across six steps, that
  prediction failed — the curve is U-shaped rather than monotonic, and Thin is worse than
  Regular. The explanation was rewritten as a two-directional mechanism; see §3.3.
  **The observation itself never changed; what changed was the explanation of it.**

· Single model (DeepSeek-OCR). Chinese and English only; generalization across models and
  across other writing systems is untested.

· The headline QA result rests on the thinnest sample: V1 uses only 8 passages and 32 decisions
  per cell, giving an accuracy step of 0.25. For comparison: RQ3 132 points, RQ6 116, RQ8 240,
  RQ9 360, RQ10 360, RQ12 320, exp0 100, RQ5b 48.
```

### 4.5 The headline claim was overturned twice by this report's own experiments

Both revisions are retained in full, without concealment:

```
1  The mechanistic explanation "bold fills in the counters" (proposed in RQ8)
   was falsified by RQ9's six-step weight curve — the curve is U-shaped, not monotonic,
   and Thin is worse than Regular. Rewritten as a two-directional mechanism. See §3.3.

2  "The bottleneck is the minimum legible glyph size, not encoder capacity"
   (the original headline claim) had its exclusivity overturned by RQ2b's English control —
   when English glyphs are perfectly legible, recognition capacity binds anyway.
   Rewritten as three constraints. See §3.8.
```

**The criteria for both revisions were written before the experiments ran, and the criterion for
the second was deliberately biased toward protecting the original claim.** The observed data
never changed; the explanations did.

### 4.5b Two defects in the pre-registration itself

```
1  RQ12's criterion does not cover the cell "effect size clears the threshold but t does not."
   The measurement landed exactly there (0.0515 / t=1.03), so the position effect is neither
   established nor ruled out. This report records the gap as-is and did not retrofit the
   criterion. See §3.10.1.

2  RQ12's pre-registration asserted that "the traditional-character confound in the long-form
   corpus does not affect the conclusion, since all comparisons are made within the same
   corpus." That judgment was wrong. Traditional characters push Chinese into a repetition
   collapse regime (length_ratio 2.4–3.3), where no independent variable produces a measurable
   effect, and the Chinese arm was voided. See §3.10.2.
```

**The second item is a failure of this report at the very task of declaring limitations** — the
limitation *was* declared in advance, but the judgment about its consequences was wrong.

### 4.6 Design defects in individual experiments

```
· RQ3's three conditions have unequal effective sample sizes (A covers 20 passages, B and C
  12 each). Cause: after whitespace normalization the corpus contains spaces; shuffling changes
  the space distribution, which changes line breaking and canvas capacity, so different passages
  overflow. This is selection bias. Correct fix: keep only passages that fit in all three
  conditions. RQ8 adopted a different avoidance — never skip overflow, truncate the reference to
  the actual rendered length, so every cell has data and nothing is selectively excluded.

· RQ3's stratified conclusion relies on post-hoc exclusion of hallucinated samples, which was not
  pre-registered. The direction of the filter was verified safe: condition A's hallucination rate
  (13%) exceeds C's (5%), so exclusion works against C, making the reported difference
  conservative.

· RQ5's first version had a confound, measuring "rarity" while claiming to measure "complexity."
  The first-version data is retained, corrected by RQ5b.

· exp0's capacity calibration failed: the N ceiling was set to 1600 and no font size overflowed
  at that value, so no font size's true capacity limit was measured.

· RQ8's density dimension never engaged: 800 characters never overflowed the 1024 canvas at any
  font or size, so the "bold is wider and therefore fits less" cost was never actually examined.
  See §3.2.

· The judge uses startswith("1"); any return not in that format counts as a miss. The measured
  malformed-return rate is 0/288, so this introduces no actual error.

· RQ2's arm B did not fill the canvas for English at size 12 (the 9000-character text cap was
  too short; the canvas holds about 12000), voiding that cell. Corrected by RQ2b using a
  long-form stream corpus.

· RQ2's sample windows overlapped heavily (about 76% for Chinese), so samples were far from
  independent and the Welch t degrees of freedom were overstated. Corrected in RQ2b to
  essentially non-overlapping windows.

· RQ2b's Chinese long-form corpus contains many traditional characters (12.4% of characters fall
  outside the short corpus's common set), making it substantially harder than RQ2's corpus; the
  Chinese figures are not comparable between them. See §3.8.8.

· §3.8.4's capacity control did not originally exclude a position effect. This was measured
  separately in RQ12 (§3.10): position explains 4.1%, capacity 95.9%, and the capacity
  conclusion stands. The position effect itself is neither established nor ruled out
  (0.0515 / t = 1.03); see §3.10.1.

· RQ12's "bottom" condition occasionally renders one line fewer (e.g. 754 characters versus 800
  in one sample). Rendering less lowers that condition's CER, i.e. it **understates** the
  bottom-position penalty. The direction is conservative and does not affect the direction of
  the "position explains only 4%" conclusion.
```

---

## 5. Open Questions

**Whether the OCR round-trip is pure waste.** The current pipeline is
image → restore full text → language model answers. If only question answering is needed, the
restoration step may be redundant.

A token accounting independent of model choice:
```
Current  vision encoding 256 + restored full text ≈2000 + full text as input again ≈2000 + answer
Direct   vision encoding 256 + question + answer
The current architecture pays roughly 4000 extra tokens purely to move the text through one
extra hop.
```

Whether accuracy suffers is unverified: the only available multimodal endpoint is a lightweight
thinking variant, which would compound model-capability confounds and contaminate the token
comparison, so this report draws no conclusion.

**Where errors fall matters more than how many there are.** §3.7 shows CER decoupling from QA
accuracy: at L = 2000 the character error rate is only 0.136 higher (not significant), yet QA
accuracy falls from 0.844 to 0.375. One testable explanation is that errors are unevenly
distributed — if they concentrate on the personal names, numbers, and dates that questions
happen to ask about, a few character errors can collapse QA entirely; if they scatter across
function words and modifiers, the impact is negligible. The test is to align V1's saved
compression artifacts against the originals and count the proportion of errors falling on
entities versus non-entities. This analysis needs no additional inference; the required data
(`compressed_text`) is already in `results/v1_qa_compare.jsonl`.

**If that explanation holds, it has a direct implication for evaluation methodology**: using CER
as the sole fidelity metric systematically understates the downstream risk of optical
compression, and a position-sensitive metric such as key-entity recall should be used instead.

**Position within the canvas — answered by RQ12; the question is retained here for auditability.**
This was an open item in this section and has now been measured: position explains 4.1% and
recognition capacity 95.9%, so §3.8's conclusion stands. See §3.10. **The position effect itself
is nevertheless neither established nor ruled out** (point estimate 0.0515, t = 1.03, landing
exactly in a cell the pre-registered criterion failed to cover); see §3.10.1.

**Whether fine-tuning can raise the ceiling.** Every experiment in this report uses **frozen,
off-the-shelf weights**, so strictly speaking all conclusions hold only for that set of weights.
DeepSeek-OCR is MIT-licensed with open weights and inference code, and public precedent for LoRA
fine-tuning exists (Unsloth reduced CER from 149% to 60% with 200k Persian samples and 60
training steps). Training data for this task can be generated without limit by the renderer at
zero labeling cost, making it a self-supervised setting. **This is the only untouched direction
that could overturn every density conclusion in this report.** A feasibility assessment and
proposed design are in `docs/训练可行性.md`.

---

## 6. Reproducibility

```
Code and data     fully open
Pre-registration  docs/研究方案.md, committed before every experiment
Random seed       20260729
Raw results       results/*.jsonl, including first-version data from corrected experiments
Analysis scripts  experiments/analyze_*.py; every statistic in this report is recomputable
Corpus builders   build_corpus.py (curated Chinese) / build_corpus_en.py (English)
                  build_corpus_long.py (long-form streams, for canvas-filling arms)
                  build_corpus_zh_stream.py (simplified Chinese stream, for RQ12b)
```

**Every number in this report is computed from data under `results/` via
`experiments/analyze_*.py`.** During writing, several figures were found in the documentation
with no corresponding saved data; all were re-run or removed:

```
judge_grounding.jsonl   The judge probe in §2.3. An earlier 100%/31% pair came from an ad-hoc
                        probe whose output was never saved. On re-running, the measured values
                        are 86%/72%, which disagree with the original record; the re-run governs.
analyze_v1.py           V1's significance had no script; now fixed in code, with a
                        passage-paired test added.
analyze_rq6.py          RQ6's statistics had no script; now fixed in code.
```

**A note on the model's determinism**: at temperature 0, RQ8 and RQ9 reproduced six overlapping
cells to four decimal places across independent runs. Re-running any experiment in this report
should therefore reproduce its numbers exactly, not merely within noise.
