# VLM Evaluation — MMMU, MMBench, MME, POPE, SEED-Bench, and the Handoff

## Why this matters

Picking a VLM (chapter 02) and fine-tuning one (chapter 03) only mean anything if you can **measure** whether the result is good. "The demo looks nice" scales very poorly across teams. The staff-level ask is a **benchmark plan** — a small suite of public and internal evaluations that a manager, a product owner, or a peer team can read and conclude "ship" or "do not ship."

The complication is that no single VLM benchmark captures the full task space. MMMU measures college-level academic reasoning; MMBench measures core perception + reasoning dimensions; MME measures fine-grained yes/no probing; POPE measures object-hallucination specifically; SEED-Bench measures video + image jointly; OCRBench measures text-reading. Each measures a different corner. You must pick the right 4–5 corners for your product and know what each benchmark can and cannot tell you.

This chapter pins what each benchmark actually tests, where it under-reports, and how the CV engineer hands off the **app-layer** VLM evaluation harness (traces, judges, eval-gated CI/CD, online eval) to the `ai-eval-engineer` peer at level 30.

## The evaluation landscape at engineer depth

### MMMU — Massive Multi-discipline Multimodal Understanding

[**MMMU** (Yue et al., CVPR 2024, [arXiv:2311.16502](https://arxiv.org/abs/2311.16502))](https://arxiv.org/abs/2311.16502) — ~11.5K college-level problems across 30 subjects (physics, chemistry, biology, economics, art, medicine, …), each with diagrams, charts, or images. Multiple choice.

- **What it measures.** Cross-disciplinary, reasoning-heavy, chart / diagram / figure comprehension at a level that requires domain knowledge.
- **What it does not measure.** Long-tail perception, OCR noise, grounding, multi-turn chat, hallucination. MMMU is "can your VLM handle an exam" — valuable as a general intelligence proxy, misleading if your product is "read invoices."
- **Scores you will see.** Open-weights frontier is roughly 50–70% on MMMU validation at the time of writing; the top closed-weights are ~70–80%; human experts hit ~80–90%. <!-- needs-research: refresh these numbers against the current leaderboard before shipping to learners; MMMU scores drift monthly. -->
- **Pitfall.** MMMU answer leakage has been reported — some questions are findable on the open web. Treat score deltas < 2% as noise.

MMMU-Pro ([arXiv:2409.02813](https://arxiv.org/abs/2409.02813)) is the harder successor.

### MMBench

[**MMBench** (Liu et al., ECCV 2024, [arXiv:2307.06281](https://arxiv.org/abs/2307.06281))](https://arxiv.org/abs/2307.06281) — ~3K multiple-choice questions organised along a **two-level ability taxonomy**: perception (object recognition, OCR, attribute, spatial relation) and reasoning (logic, physical, future prediction). Hierarchically scored, so you get per-dimension gradient of where a VLM is weak.

- **What it measures.** Core VLM capability on tight, benchmarkable sub-skills. The dimension breakdown is the useful part — a VLM can have strong overall score but a hole in, say, spatial-relation.
- **Pitfall.** Multiple choice is easier than open-ended. A VLM that scores 85% on MMBench can still hallucinate on free-form answers.
- **The circular-evaluation trick.** MMBench permutes answer choices to detect models that chose a letter position over the content; strongly recommended to run the circular version.

### MME — the yes/no micro-probe

[**MME** (Fu et al., [arXiv:2306.13394](https://arxiv.org/abs/2306.13394))](https://arxiv.org/abs/2306.13394) — a hand-curated set of ~2300 yes/no questions across 14 fine-grained sub-tasks (existence, count, position, colour, OCR, poster recognition, …). Each question is paired with its negation; the model has to answer both correctly to score.

- **What it measures.** Fine-grained perception, not reasoning. MME is the benchmark that catches VLMs that "always say yes" (a surprisingly common failure mode).
- **The pair-correct trick.** For each question, you ask the positive ("Is there a cat?") and the negation ("Is there no cat?"). Both must be correct. This is strictly harder than independent accuracy — it is the metric that exposes yes-biased decoders.
- **Pitfall.** MME is small; a single prompt format can shift the score by several points. Pin the prompt.

### POPE — Polling-based Object Probing Evaluation (the hallucination benchmark)

[**POPE** (Li et al., EMNLP 2023, [arXiv:2305.10355](https://arxiv.org/abs/2305.10355))](https://arxiv.org/abs/2305.10355) — the canonical **object-hallucination** benchmark. Given a COCO image, the model is asked a yes/no question about the presence of a specific object. The negatives are sampled three ways:

- **Random** — random COCO classes not in the image.
- **Popular** — the most frequent COCO classes not in the image (a stronger negative than random).
- **Adversarial** — classes that frequently co-occur with the image's true classes but are not actually present (the hardest negative).

Metrics: Accuracy, Precision, Recall, F1, and crucially the **yes ratio** (fraction of answers that are "yes"). A model with yes ratio near 90% is hallucinating; a healthy model's yes ratio sits near 50%.

- **What it measures.** Specifically, **object hallucination** — does the model say "yes, there is a dog" when there is no dog?
- **What it does not measure.** Attribute hallucination, relation hallucination, OCR hallucination, counterfactual hallucination. POPE is a floor, not a ceiling.
- **How you use it.** Report POPE-pop F1 and POPE-adv F1; report the yes ratio next to each. A high F1 with a high yes ratio is suspicious.

POPE is the benchmark you quote when a reviewer asks "is your fine-tuned VLM hallucinating more than the base?" — it is the one test that answers the question cheaply.

### SEED-Bench

[**SEED-Bench** (Li et al., CVPR 2024, [arXiv:2307.16125](https://arxiv.org/abs/2307.16125))](https://arxiv.org/abs/2307.16125) and [**SEED-Bench-2** (arXiv:2311.17092)](https://arxiv.org/abs/2311.17092) — 19K multiple-choice questions across 12 dimensions covering **both image and video** understanding. The video dimensions are the differentiator from MMBench.

- **What it measures.** Spatial understanding on images + temporal understanding on video.
- **What to pick.** If the product consumes video, SEED-Bench's video dimensions are a necessary addition to any eval plan.

### Task-specific benchmarks — where the real signal lives

MMMU / MMBench / MME / POPE / SEED-Bench are **generalist** benchmarks. Products rarely live in the generalist corner. Pair each generalist number with a task-specific benchmark that matches your traffic:

| Capability | Benchmark |
|---|---|
| General VQA | **VQAv2** ([arXiv:1612.00837](https://arxiv.org/abs/1612.00837)), **GQA** ([arXiv:1902.09506](https://arxiv.org/abs/1902.09506)), **OK-VQA** ([arXiv:1906.00067](https://arxiv.org/abs/1906.00067)), **A-OKVQA** ([arXiv:2206.01718](https://arxiv.org/abs/2206.01718)) |
| Document VQA | **DocVQA** ([arXiv:2007.00398](https://arxiv.org/abs/2007.00398)), **InfographicVQA** ([arXiv:2104.12756](https://arxiv.org/abs/2104.12756)) |
| OCR | **OCRBench** ([arXiv:2305.07895](https://arxiv.org/abs/2305.07895)), **TextVQA** ([arXiv:1904.08920](https://arxiv.org/abs/1904.08920)), **TextCaps** ([arXiv:2003.12462](https://arxiv.org/abs/2003.12462)) |
| Chart / plot understanding | **ChartQA** ([arXiv:2203.10244](https://arxiv.org/abs/2203.10244)), **PlotQA** ([arXiv:1909.00997](https://arxiv.org/abs/1909.00997)) |
| Grounding | **RefCOCO / RefCOCO+ / RefCOCOg** ([arXiv:1608.00272](https://arxiv.org/abs/1608.00272)) |
| Math reasoning on images | **MathVista** ([arXiv:2310.02255](https://arxiv.org/abs/2310.02255)) |
| Video QA | **MVBench** ([arXiv:2311.17005](https://arxiv.org/abs/2311.17005)), **Video-MME** ([arXiv:2405.21075](https://arxiv.org/abs/2405.21075)) |
| Real-world broad eval | **MM-Vet** ([arXiv:2308.02490](https://arxiv.org/abs/2308.02490)), **LLaVA-Bench-in-the-wild** ([LLaVA repo](https://github.com/haotian-liu/LLaVA)) |
| Hallucination (beyond POPE) | **HallusionBench** ([arXiv:2310.14566](https://arxiv.org/abs/2310.14566)), **AMBER** ([arXiv:2311.07397](https://arxiv.org/abs/2311.07397)) |

Public leaderboards worth watching: [**OpenCompass VLMEvalKit**](https://github.com/open-compass/VLMEvalKit) and the [**Open LLM Leaderboard**](https://huggingface.co/spaces/opencompass/open_vlm_leaderboard) (VLM track). Both run a standardised harness so cross-model numbers are comparable — treat other published numbers with scepticism, since prompt format and preprocessing shift scores by several points.

## The right benchmark plan — 4–5 corners of your task space

A workable plan picks one benchmark per capability your product actually needs. Example for an "answer questions about retail product images" product:

```
Generalist capability check    : MMBench (circular), POPE-pop + POPE-adv
Reasoning floor                : MMMU-val (sanity; not the primary signal)
Task-specific                  : TextVQA (packaging reads), ChartQA (shelf-tag reads)
Internal gold set              : 500-example hand-curated eval on our traffic
Hallucination guard            : POPE-pop (yes-ratio reported); + HallusionBench if risk is high
```

Rules of thumb:

1. **Report 4–5 numbers, not 20.** A one-line decision rubric ("MMBench stable, POPE-pop F1 +3, internal eval +12") lands with product and leadership. A 20-number table does not.
2. **Internal gold eval beats everything.** Public benchmarks are not your traffic. A 500-example gold set on your real-world inputs is the number that predicts shipping behaviour.
3. **Always report POPE-adv + yes ratio** when fine-tuning. The most common fine-tune regression is "the model got good on our task but is now saying yes too often."
4. **Use the same harness across runs.** Switching from LLaVA-eval to VLMEvalKit mid-project makes historical comparisons impossible.
5. **Pin the prompt format.** Benchmark prompts are deceptively load-bearing. The MMBench "Answer with the letter" prompt vs free-form adds or subtracts several points.

## What good evaluation infra looks like

The CV engineer builds this infrastructure for the model-choice and fine-tune loops. Rough shape:

```
eval/
  configs/
    mmbench.yaml     — test set, prompt format, judge model
    pope.yaml
    internal-gold.yaml
    ...
  harness/
    run.py           — unified entry point: one command runs all configs
    judges/
      lmm_judge.py   — LLM-as-judge for open-ended questions
      exact_match.py — for multiple-choice
    metrics/
      per_dimension.py
      yes_ratio.py
  reports/
    2026-01-15-qwen2vl-7b-sft-v3.json   — one JSON per training run
```

Three principles:

- **Deterministic**: same seeds, same prompts, same subset — rerun → same number to within noise.
- **Cheap to extend**: adding a new benchmark is a config change, not a code change.
- **Diff-friendly**: the output is JSON so a reviewer can read `git diff` between two runs' reports.

[`open-compass/VLMEvalKit`](https://github.com/open-compass/VLMEvalKit) and [`EleutherAI/lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness) (text-side) are the public reference implementations. Build on top of VLMEvalKit; do not roll your own harness from scratch unless you have a very specific reason.

## The handoff to `ai-eval-engineer` (peer, level 30)

The CV engineer owns **model-choice eval** — the per-release, per-fine-tune, per-checkpoint quality measurement that decides what gets promoted. The `ai-eval-engineer` peer owns **app-layer eval** — the eval of the full user-facing product, with all its prompts, tool calls, chat state, and online feedback.

The boundary:

**CV engineer owns:**

- Model-level benchmark selection (MMBench, POPE, task-specific, internal gold).
- Model-level eval harness (deterministic, diff-friendly reports).
- Per-release fine-tune-vs-baseline reports.
- Hallucination profiling (POPE + HallusionBench + any domain-specific hallucination tests).

**`ai-eval-engineer` owns (and you escalate to them for):**

- **Tracing and observability** — every production call captured with inputs, model version, output, latency, user feedback. OpenTelemetry-style tracing adapted to LLM / VLM calls.
- **LLM-as-judge pipelines at app-layer** — evaluating free-form responses against rubrics, not against multiple-choice ground-truth. Judge model selection, bias control, calibration.
- **Eval-gated CI/CD** — every PR runs the eval suite; regressions block merge. This is a pipeline concern the eval engineer owns end-to-end.
- **Online eval** — A/B tests, shadow traffic, human-review queues, drift monitoring.
- **Rubric design and labelling operations** — maintaining the evaluation taxonomy as the product evolves.

The handoff artefact is a **capability eval report** plus a **capability matrix**:

```
Backbone                                : qwen2-vl-7b-ft-v3
Model-level eval (ours; deterministic)  :
  MMBench-EN (circular)   56.7  (base 55.2, +1.5)
  POPE-pop F1             89.3  (base 86.8, +2.5)  yes-ratio 0.52
  POPE-adv F1             82.1  (base 78.4, +3.7)  yes-ratio 0.53
  ChartQA                 42.6  (base 38.1, +4.5)
  Internal gold (ours)    84.0  (base 72.1, +11.9)
  HallusionBench          37.2  (base 38.0, −0.8)  *watchlist*
Capability matrix for product-level eval:
  ✓ Robust to photo quality variation
  ✓ Follows "strict JSON output" instruction
  ✓ Handles our proprietary SKU format
  ⚠ Hallucination profile on ambiguous crops needs product-eval scrutiny
  ⚠ Multi-turn behaviour not covered in model-eval; hand to app-layer
Preprocessing contract                  : qwen2-vl processor commit SHA = ...
Prompt contract                         : system prompt v4; chat template v1.3
Serving surface                         : vlm-service@v3.2
```

The point of the matrix is that the eval engineer picks up with the **product-level** evaluations (user-trace replay, LLM-judge rubrics, user-satisfaction signals) with a clear view of what the model does and does not do, and what the CV engineer already measured.

## Pitfalls that keep showing up

- **Cherry-picking benchmarks.** "We beat Qwen2-VL on MMMU-art-and-design" is meaningless without the full dimension breakdown. Report the full breakdown or a fair subset.
- **Mismatched prompts.** Different VLMs have different canonical chat templates; running benchmark X with the wrong template under-reports a model by several points. Use the harness's model-specific prompt plugin.
- **Judge-model contamination.** If the LLM-as-judge for your internal eval is the same family as the generator, you get a free few points. Use a different family.
- **Eval set in training data.** If the base model or fine-tune generator saw your eval set, your eval is compromised. Freeze your gold images out of every generation / training pipeline.
- **Single-seed scores.** Sampling-based generation introduces noise; report mean ± std over at least 3 seeds for small benchmarks, or use greedy decoding and report once (preferred for reproducibility).
- **Ignoring POPE yes-ratio.** 90% POPE accuracy with 85% yes-ratio is a hallucination disaster, not a success.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Yue et al. — [MMMU (CVPR 2024, arXiv:2311.16502)](https://arxiv.org/abs/2311.16502) | The academic-reasoning generalist benchmark | 45 min |
| Liu et al. — [MMBench (ECCV 2024, arXiv:2307.06281)](https://arxiv.org/abs/2307.06281) | Dimension-decomposed VLM capability eval | 60 min |
| Fu et al. — [MME (arXiv:2306.13394)](https://arxiv.org/abs/2306.13394) | Fine-grained yes/no probing; pair-correct metric | 30 min |
| Li et al. — [POPE (EMNLP 2023, arXiv:2305.10355)](https://arxiv.org/abs/2305.10355) | The object-hallucination benchmark everyone cites | 45 min |
| Li et al. — [SEED-Bench (CVPR 2024, arXiv:2307.16125)](https://arxiv.org/abs/2307.16125) + [SEED-Bench-2 (arXiv:2311.17092)](https://arxiv.org/abs/2311.17092) | Image + video capability eval | 45 min |
| [OpenCompass VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | The canonical VLM eval harness | 60 min |
| [Open VLM Leaderboard](https://huggingface.co/spaces/opencompass/open_vlm_leaderboard) | Current public rankings; where to compare new checkpoints | 30 min |
| Yu et al. — [MM-Vet (arXiv:2308.02490)](https://arxiv.org/abs/2308.02490) | Capability-oriented eval; integrated LLM-as-judge | 45 min |

## Summary

- No single benchmark covers VLM capability — pick 4–5 corners that match your product (generalist + task-specific + hallucination guard + internal gold).
- MMMU = academic reasoning; MMBench = dimensioned core capability; MME = fine-grained yes/no with pair-correct; POPE = object hallucination; SEED-Bench = video added.
- Always report POPE-pop + POPE-adv F1 with yes-ratio next to them; fine-tunes commonly regress on hallucination silently.
- Build eval infra on [`VLMEvalKit`](https://github.com/open-compass/VLMEvalKit) — deterministic, config-driven, diff-friendly JSON reports.
- CV engineer owns model-level eval (fine-tune-vs-baseline reports); hand off app-layer eval harness (traces, judges, eval-gated CI/CD, online eval) to `ai-eval-engineer` with a one-page capability matrix.
- Chapter 06 wraps the module with the peer-boundary contracts to `nlp-engineer` and `senior-agentic-ai-engineer`.
