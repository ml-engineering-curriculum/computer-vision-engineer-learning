# mod-105-vision-language-and-multimodal-models: Vision-Language and Multimodal Foundation Models

**Estimated effort:** 18 hours.

## Learning objectives

- Read CLIP and SigLIP at engineer depth — contrastive image-text pretraining, zero-shot classification, embedding-based retrieval — and ship a CLIP-family embedder as the default in the organisation.
- Compare instruction-tuned VLM families — BLIP-2 (Q-Former), Flamingo (perceiver resampler), LLaVA / LLaVA-NeXT (projector-tuned), InternVL, Qwen-VL / Qwen2-VL (grounding + OCR), PaliGemma, CogVLM (visual-expert) — and pick for the organisation's VLM backbone.
- Ship a VLM fine-tune — visual-instruction-tuning dataset preparation, image-token budget, projector-only vs. full-parameter tune, LoRA where it fits; hand off the deep post-training recipe (SFT / PEFT / RLHF / DPO) to `fine-tuning-engineer` (peer, level 30).
- Ship open-vocabulary detection by bridging a VLM with Grounding DINO or OWL-ViT; evaluate on LVIS / Open Images rare classes.
- Evaluate VLMs on MMMU, MMBench, MME, POPE (hallucination), SEED-Bench, and task-specific capability benchmarks; hand off the app-layer VLM evaluation harness (traces / judges / eval-gated CI/CD / online eval) to `ai-eval-engineer` (peer, level 30).
- Cite the boundary to `nlp-engineer` (peer, level 30) on the language-side depth and to `senior-agentic-ai-engineer` (peer, level 40) on VLM-as-tool for agents.

## Chapters

1. [CLIP and SigLIP at engineer depth](./01-clip-and-siglip-at-engineer-depth.md) — contrastive image-text pretraining, zero-shot classification, embedding retrieval, and standardising a CLIP-family embedder as the organisational default.
2. [Instruction-tuned VLM families — architecture comparison](./02-instruction-tuned-vlm-families.md) — BLIP-2, Flamingo, LLaVA / LLaVA-NeXT, InternVL, Qwen-VL / Qwen2-VL, PaliGemma, CogVLM, and the decision rubric for picking a backbone.
3. [Visual instruction tuning and the VLM fine-tune recipe](./03-visual-instruction-tuning-and-the-fine-tune-recipe.md) — dataset preparation, image-token budgeting, trainable-parameter selection, and the handoff to `fine-tuning-engineer`.
4. [Open-vocabulary detection — bridging a VLM with Grounding DINO / OWL-ViT](./04-open-vocabulary-detection-with-vlm-bridges.md) — proposer / verifier patterns, Grounding DINO + OWLv2 contracts, LVIS-rare evaluation.
5. [VLM evaluation — MMMU, MMBench, MME, POPE, SEED-Bench, and the handoff](./05-vlm-evaluation-benchmarks-and-hallucination.md) — benchmark-plan construction, hallucination profiling, and the handoff to `ai-eval-engineer`.
6. [Peer boundaries — NLP engineer and senior agentic AI engineer](./06-peer-boundaries-nlp-and-agentic.md) — language-side depth contract with `nlp-engineer`; VLM-as-tool contract with `senior-agentic-ai-engineer`.

## Structure

- `01-…md` … `06-…md`: lecture chapters (above).
- `exercises/`: per-exercise prompts for the module's seven shipping-shaped tasks.
- `labs/`: long-form hands-on labs (scaffolded).
- `quizzes/`: knowledge checks (scaffolded).
- `resources.md`: external references and curated reading list.

## Position in the curriculum

- **Upstream**: [mod-102 (backbones + pretraining)](../mod-102-deep-cv-architectures-and-pretraining/) gives the ViT / ConvNeXt vocabulary this module's vision towers use; [mod-103 chapter 06](../mod-103-detection-segmentation-tracking-production/06-open-vocabulary-detection-and-segmentation.md) covers the open-vocab detectors this module's chapter 04 bridges to.
- **Downstream**: [mod-106 (generative + diffusion)](../mod-106-generative-vision-and-diffusion/) uses CLIP / SigLIP / T5 text encoders as the guidance signal for text-to-image models; [mod-108 (evaluation + robustness)](../mod-108-cv-evaluation-robustness-and-safety/) extends the capability-evaluation discipline from chapter 05 to robustness and safety.
