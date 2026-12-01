# exercise-06: VLM Evaluation Plan — MMMU, MMBench, POPE, and the Internal Gold Set

**Estimated effort:** 2 hours (design + harness setup; full eval runs are longer wall-clock).

## Objective

Produce the **VLM evaluation plan** your team will run on every candidate backbone and every fine-tune release. The plan is a short document — plus a working harness skeleton — that implements chapter 05's "4–5 corners of your task space" discipline on your product's specific traffic shape.

Two deliverables:

- A ~1-page **plan document** naming 4–5 benchmarks, the rationale for each, and the "ship / do not ship" decision rule.
- A **running harness** (built on [OpenCompass VLMEvalKit](https://github.com/open-compass/VLMEvalKit) or an equivalent) that produces the plan's numbers as deterministic JSON, on the backbone you chose in exercise-02.

The point is not to run every benchmark; the point is to pick the right 4–5 and know why.

## Prerequisites

- Chapter 05 (VLM evaluation benchmarks).
- Your backbone pick from exercise-02 (one VLM).
- [OpenCompass VLMEvalKit](https://github.com/open-compass/VLMEvalKit) installed locally, or a willingness to build a minimal eval harness from scratch.
- Hugging Face `datasets` with internet access to pull the public benchmarks.

## Problem statement

Step through the four phases a staff CV engineer runs for any serious VLM eval plan.

### Phase 1 — Scope the product

In the plan document, write one paragraph on **what the product actually does**. Example: "Users send a photo of a plant-floor gauge and ask for its current reading. The VLM must OCR the number, handle poor lighting, and refuse when the gauge is occluded."

From this, derive the **capabilities that matter**:

- OCR / text-in-image reading? Yes / no / critical.
- Grounding / bounding-box output? Yes / no / critical.
- Multi-turn conversation? Yes / no / critical.
- Chart / plot comprehension? Yes / no / critical.
- Refusal / "I cannot see X" handling? Yes / no / critical.
- Video? Yes / no / critical.
- Document / long-page understanding? Yes / no / critical.

### Phase 2 — Pick 4–5 benchmarks

Chapter 05's rubric: one generalist + one task-specific + one hallucination guard + one internal gold set + optionally one capability-specific. Document your picks:

| Role | Benchmark | Rationale |
|---|---|---|
| Generalist capability | MMBench-EN (circular) | Covers core perception + reasoning; dimension-decomposed |
| Hallucination guard | POPE (popular + adversarial, F1 + yes-ratio) | The canonical object-hallucination test |
| Task-specific | `<your pick>` — e.g., OCRBench, ChartQA, DocVQA | Matches what your product actually does |
| Internal gold set | 100 hand-curated examples from your traffic | The number that predicts production behaviour |
| Capability-specific (optional) | `<your pick>` — e.g., RefCOCO for grounding | Add only if a critical capability is not covered above |

Each row needs a one-sentence justification and a URL to the benchmark.

### Phase 3 — Build the harness

Use VLMEvalKit if it already includes your benchmarks:

```
pip install git+https://github.com/open-compass/VLMEvalKit.git

python run.py --data MMBench_DEV_EN POPE OCRBench ChartQA_VAL --model Qwen2VLChat  --work-dir runs/qwen2vl-7b
```

If it does not include a benchmark you need (common for OCRBench, specific POPE splits, or your internal gold set), add a minimal custom benchmark class following their contribution guide.

For the internal gold set:

- Collect 100 `(image, prompt, ground-truth, judge-rubric)` records.
- Use LLM-as-judge or exact-match-with-normalisation depending on output format.
- Pin the judge model and version; include it in the plan document.

### Phase 4 — The decision rule

Write the **ship / do not ship** rule in the plan document. Example:

```
Ship candidate X if:
  MMBench-EN  ≥ baseline + 0.0 pp  (no regression)
  POPE-pop F1 ≥ baseline − 1.5 pp
  POPE-adv F1 ≥ baseline − 1.5 pp AND yes-ratio ∈ [0.45, 0.55]
  OCRBench    ≥ baseline + 2.0 pp OR internal-gold ≥ baseline + 5.0 pp
  Internal-gold accuracy ≥ 75% absolute
```

The rule should be **auditable** — a reviewer runs the harness, reads one JSON, and knows ship / no-ship. Do not leave qualitative judgement calls in the critical path.

## Required deliverables

1. `eval_plan.md` — the plan document. ~1 page. Contains: scope, benchmark picks, decision rule, cadence, open questions.
2. `run_eval.py` + configs — the harness. Deterministic. One command runs all five benchmarks on one VLM and produces `reports/<timestamp>-<model>.json`.
3. `reports/<timestamp>-<model>.json` — the output of running the harness on your exercise-02 backbone. Include at least the five benchmark numbers from phase 2.
4. `handoff-to-ai-eval-engineer.md` — chapter 05's one-page handoff artefact. Fill in the real numbers from your run.

## Requirements

1. Every benchmark run is **deterministic** — same seed, same prompt, same decoding → same JSON.
2. The chat template is the backbone's canonical template; no hand-rolled prompts.
3. Report POPE's **yes-ratio** next to F1 — a reader seeing only F1 gets the wrong story.
4. The handoff doc has no `TBD` entries. Every field has a value, even if that value is "N/A — not yet measured".
5. The decision rule is a **boolean function** of the report JSON — show the function (10 lines of Python is enough).

## Starter guidance

- **Start with VLMEvalKit even if the setup is heavier than lm-eval-harness.** It saves you from re-implementing MMBench's circular eval, POPE's yes-ratio, and chat-template plumbing per backbone — all three are deceptively load-bearing.
- **Internal gold set is the hard part.** Budget 60 minutes to collect and label 100 examples; if you cannot label 100, start with 30 and acknowledge the small-sample noise in the plan.
- **LLM-as-judge.** For free-form outputs (summaries, descriptions), use GPT-4 / Claude / an open LLM as a judge. Pin the judge version. Chapter 05's rule: do not use the same model family as judge and candidate — you will measure bias, not quality.
- **Multiple seeds.** With `do_sample=False`, seeds don't matter; use greedy decoding for benchmarks. If a benchmark requires sampling (rare), report mean ± std over 3 seeds.
- **POPE's three splits.** The `popular` and `adversarial` splits are what you want. The `random` split is noise-tolerant and uninformative; skip it.
- **Do not chase leaderboard points.** The point is to characterise *your* backbone, not to climb MMBench. Chapter 05 is explicit about this.

## Acceptance criteria

A reviewer can:

1. Run `python run_eval.py --model <your-backbone>` and reproduce the JSON report within noise.
2. Read `eval_plan.md` and know which 5 corners of VLM capability are measured, and why those five.
3. Read the decision rule and implement it as 10 lines of Python against the JSON.
4. Read `handoff-to-ai-eval-engineer.md` and know what the next-level peer will build on top (traces, judges, eval-gated CI, online eval).
5. Confirm determinism by re-running the harness and diffing the two JSONs — only timestamps and run IDs should change.

Self-check: if your fine-tune beats the base model on MMBench but regresses POPE yes-ratio from 0.51 to 0.68, does your decision rule ship it? If yes, revise the rule.

## Stretch goals

- **Eval-gated PR check (CI stub).** Add a GitHub Action (or script that simulates one) that runs the harness on a subset (10–50 examples per benchmark) within 10 minutes and gates PR merge. This is the stub the `ai-eval-engineer` extends to the full product-eval CI.
- **Add HallusionBench.** Chapter 05 recommends it as a supplement to POPE. Run it; report delta from POPE-only.
- **LMM-as-judge calibration.** Pick a subset of 20 internal-gold examples; have two humans label them; measure human-human agreement and then LLM-judge-vs-human agreement. This is the bias-check that chapter 05 insists on before trusting a judge.
- **Multi-backbone eval.** Run the same harness on 3 backbones (your exercise-02 winner + two others). Produce a 3-column comparison; identify where the winner wins and where the alternates would have been better choices.
- **Dashboard.** Pipe the JSON into a static-HTML dashboard (markdown-to-HTML or [Streamlit](https://streamlit.io)) with historic runs. This is the shape the `ai-eval-engineer` will scale up.
- **Benchmark drift detector.** Store the raw per-example predictions (not just the aggregate number); on the next release, flag any question that *flipped* its answer. This catches silent regressions the aggregate misses.
