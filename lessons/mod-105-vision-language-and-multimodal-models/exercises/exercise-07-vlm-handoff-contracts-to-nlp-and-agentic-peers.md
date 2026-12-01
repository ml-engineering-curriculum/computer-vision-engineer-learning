# exercise-07: VLM Handoff Contracts — to `nlp-engineer` and `senior-agentic-ai-engineer`

**Estimated effort:** 1 hour.

## Objective

Produce the two **peer-boundary contracts** chapter 06 defined, concretely for the backbone you picked in exercise-02 and the fine-tune you produced in exercise-03:

1. A **release checklist** for coordinating with `nlp-engineer` on every VLM release.
2. A **VLM-as-tool contract** for coordinating with `senior-agentic-ai-engineer` on wrapping the VLM as an agent tool.

Both are one-page documents. They are the kind of artefact that saves quarters of avoidable duplicated work when done well and costs quarters when done poorly.

## Prerequisites

- Chapter 06 (peer boundaries — NLP and agentic).
- Your work from exercise-02 (the backbone pick) and exercise-03 (the fine-tune) — the contracts cite specific checkpoints and numbers.
- Your work from exercise-06 (the eval plan) — the capability matrix lives inside the agent contract.

## Problem statement

Produce two documents.

### Document 1 — `handoff-to-nlp-engineer.md`

Fills out chapter 06's NLP-boundary release checklist. Pin the following rows **with real numbers**:

```
VLM Release Handoff — nlp-engineer coordination
===============================================

Release ID            : vlm-<backbone>-ft-v<n>
Backbone              : <model-id>@<SHA>
Vision tower          : <CLIP / SigLIP / InternViT>@<SHA>
Bridge                : <projector / Q-Former / Perceiver> ; <N params> ; <N image tokens per image>
LLM inside            : <llama / qwen / gemma>-<size>@<SHA>  ← this is the row nlp-engineer will care about most
Chat template         : <template version>  ← nlp-engineer reviews
Tokeniser             : <tokeniser>@<SHA>
Context window        : <N> tokens
Fine-tune recipe      : <projector-only / LoRA / full> ; trainable params : <M>
Training data mix     : <% public / % synthetic / % domain>
Preprocessing SHA     : <processor-config-SHA>
```

```
Text-only regression check (CV runs, NLP reviews):
  Benchmark         Base     Fine-tuned   Delta    Within tolerance (±2pp)?
  MMLU (5-shot)     ...      ...          ...      ...
  IFEval            ...      ...          ...      ...
  HellaSwag         ...      ...          ...      ...
  MT-Bench*         ...      ...          ...      ...
  * If judge-model access is available; otherwise cite replacement
```

```
Open asks to nlp-engineer:
  - <specific coordination asks, e.g. "LLM base changing from llama-3.1 to llama-3.2 next quarter — can we align our release so we do a joint SFT run?">
  - <"text-only safety profile drifted on these 3 prompt classes — can you confirm your harness catches them?">
```

**Rules:**

- Every numeric field has a real number from your exercise-03 run. "TBD" is a failure.
- If a row cannot be filled (e.g., you did not run MT-Bench), explicitly write `not measured — see note` and explain in the open-asks section.
- The text-only regression table must show at least 3 benchmarks. If your fine-tuned VLM's text-only pathway degraded > 2 pp on any of them, call it out as a blocking risk.

### Document 2 — `handoff-to-agentic-engineer.md`

Fills out chapter 06's VLM-as-tool contract. Pin the following structure:

```
VLM-as-Tool Contract — senior-agentic-ai-engineer boundary
==========================================================

Tool name             : analyze_image  (or: locate | read_text | describe)
Version               : v1.0.0
Model                 : <backbone>@<SHA>  (same as Document 1)
Serving surface       : <gRPC / REST endpoint URL>
Auth                  : <bearer-token / mTLS / ...>

Input schema (JSON):
  {
    "image":   "base64-encoded bytes OR URL",
    "prompt":  "string",
    "schema":  "optional JSON schema for structured output",
    "max_tokens": "integer, default 512"
  }

Output schema (JSON):
  {
    "answer":        "string OR JSON matching input.schema",
    "confidence":    "float ∈ [0, 1] OR null",
    "grounding":     "optional list of {phrase, bbox: [x,y,w,h]}",
    "model_version": "string, matches backbone SHA",
    "trace_id":      "string, for eval + debugging",
    "latency_ms":    "integer"
  }

Error modes:
  IMAGE_TOO_LARGE       — image exceeds max dimensions; agent should downsample
  VLM_REFUSED           — model refused for safety reasons; agent should not retry verbatim
  HALLUCINATION_SUSPECTED — low confidence + known-weakness category; agent should verify
  SERVER_ERROR          — transient; agent may retry once

Latency SLO           : p50 ≤ ..., p95 ≤ ...   (from exercise-02)
Cost per call         : ~$... at ... image resolution
Capability matrix     : (from exercise-06)
  ✓  <capability model handles well>
  ✓  <capability>
  ⚠  <capability — known weakness>
  ✗  <capability — not supported>

Fallback recommendation when the tool fails:
  <concrete alternative — e.g., cheaper SigLIP zero-shot, or classical OCR>
```

**Rules:**

- Input + output schemas are real JSON schemas, not prose descriptions.
- Capability matrix has at least 4 rows backed by exercise-06 numbers.
- Latency SLO is a real number from exercise-02's benchmarking.
- Error modes include at least the four listed above; add product-specific ones if relevant.
- The "fallback recommendation" is specific — the agentic engineer can read it and swap tools in a day, not a quarter.

## Required deliverables

1. `handoff-to-nlp-engineer.md` — complete, no TBD.
2. `handoff-to-agentic-engineer.md` — complete, no TBD.
3. Optionally, a **minimal reference client** for the tool contract (`clients/python/vlm_tool.py`) showing how to call the service and handle each error mode. 50 lines of Python; the agentic engineer can import it.
4. `peer-review-notes.md` — if you can get a real peer (teammate playing `nlp-engineer` and `senior-agentic-ai-engineer`) to review the docs, capture their feedback. Even without a real peer, write a 10-line self-critique from each perspective.

## Requirements

1. Both docs are **one page each** (~500 words / ~80 lines). Longer docs do not get read; shorter docs miss load-bearing details — chapter 06's rule.
2. Every field has a real value tied to your exercise-02 / exercise-03 / exercise-06 artefacts. **No placeholders.**
3. Every open ask is phrased as a **specific coordination request**, not a general concern. "Can we coordinate the LLM-base upgrade timing" wins; "we should coordinate more" loses.
4. The agent contract's error modes have **actual conditions** — a code snippet (or 1 sentence) that describes when the server emits each code.
5. The capability matrix uses the same four-mark convention (✓ ⚠ ✗ N/A) chapter 06 defined.

## Starter guidance

- **Treat this as writing to a peer.** The peer-boundary docs are not internal CV-team documentation; they are a shared contract. Write them in the voice of "here is what you can count on from us; here is what we need from you."
- **Lead with the delta.** The first sentence of each doc should state what changed from the previous release / contract version. A manager reading only the first sentence should know whether to pay attention.
- **Verify the LLM SHA.** Chapter 06's biggest pitfall is a VLM carrying an LLM version the NLP team is not aware of. Confirm the LLM SHA in your release matches what `nlp-engineer` has in their registry.
- **Chat template matters more than it looks.** It is the single row in Document 1 that silently breaks everything downstream; make the version explicit and the diff from last release explicit.
- **The agent contract is code.** The input / output schemas should be copy-pasteable JSON. If the agentic engineer has to interpret prose to get the tool integrated, the contract has failed.

## Acceptance criteria

A reviewer can:

1. Read Document 1 and answer, in one sentence per question: What changed? What is the text-only risk? What is being asked of `nlp-engineer`?
2. Read Document 2 and, in 10 minutes, write a minimal Python client that calls the VLM tool, handles all declared error modes, and parses the output into a dataclass.
3. Point at any field in either doc and trace it back to an earlier exercise artefact (exercise-02 serving contract, exercise-03 handoff doc, exercise-06 eval report).
4. Confirm both docs are ≤ 1 page each.
5. Verify there are no `TBD` / `?` placeholders.

Self-check: if you stepped off the project tomorrow, would these two docs let a new CV engineer pick up the peer relationships without asking you questions? If not, the docs are incomplete.

## Stretch goals

- **Round-trip the agent contract.** Have a teammate role-play `senior-agentic-ai-engineer`, read Document 2, and build a mock agent that calls your (stub) service. Record the questions they ask; revise the doc to pre-answer them.
- **Add a contract-test suite.** Write a dozen pytest tests that hit the (stub) service and verify every declared behaviour — input schema validation, each error mode, latency SLO on a happy path. This is the contract version of unit tests. The agentic engineer can run it to confirm no regression on the tool side.
- **Capability-matrix diff.** For v2 of the tool, show the delta from v1 (what got added, what regressed, what was deprecated). Chapter 06's rule: the diff is what determines agent-side rework.
- **Multi-model routing.** Extend Document 2 to describe a tool that routes between two backbones (cheap 2B + expensive 7B) based on query complexity. The agent engineer then exposes it as a single tool with a complexity knob. This is a common production shape; the contract can anticipate it.
- **Security section.** Add a paragraph on prompt injection via images (adversarial text embedded in pictures). Define who owns mitigation — chapter 06's rule is shared responsibility; make the split concrete.
