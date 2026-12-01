# Resources for mod-105-vision-language-and-multimodal-models

Curated references for the chapters and exercises in this module. Grouped by topic; each entry includes what to read it for.

## Contrastive image-text pretraining (chapter 01)

- Radford et al. — [CLIP: Learning Transferable Visual Models From Natural Language Supervision (ICML 2021, arXiv:2103.00020)](https://arxiv.org/abs/2103.00020). The InfoNCE formulation; zero-shot prompting; training scale.
- Zhai et al. — [SigLIP: Sigmoid Loss for Language Image Pre-Training (ICCV 2023, arXiv:2303.15343)](https://arxiv.org/abs/2303.15343). Pairwise sigmoid loss; batch-size decoupling.
- Tschannen et al. — [SigLIP 2 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786). Current shipping default; captioner-generated data; NaFlex dynamic resolution.
- van den Oord et al. — [Representation Learning with Contrastive Predictive Coding (arXiv:1807.03748)](https://arxiv.org/abs/1807.03748). The InfoNCE contrastive-loss foundation CLIP inherits.
- Sun et al. — [EVA-CLIP (arXiv:2303.15389)](https://arxiv.org/abs/2303.15389). EVA-initialised CLIP training.
- Sun et al. — [EVA-CLIP-18B (arXiv:2402.04252)](https://arxiv.org/abs/2402.04252). Scale-up of EVA-CLIP.
- Gadre et al. — [DataComp (NeurIPS 2023, arXiv:2304.14108)](https://arxiv.org/abs/2304.14108). The dataset-side counterpart to CLIP; how data choices move the embedder.
- Xu et al. — [Demystifying CLIP Data / MetaCLIP (ICLR 2024, arXiv:2309.16671)](https://arxiv.org/abs/2309.16671). Reproducing CLIP's data curation.
- Fang et al. — [DFN (arXiv:2309.17425)](https://arxiv.org/abs/2309.17425). Data-filtering networks for CLIP training.
- [OpenCLIP (github.com/mlfoundations/open_clip)](https://github.com/mlfoundations/open_clip). The reproducible-training reference.
- [FAISS (github.com/facebookresearch/faiss) + wiki](https://github.com/facebookresearch/faiss/wiki). Vector index for CLIP embeddings.
- [ScaNN (github.com/google-research/google-research/tree/master/scann)](https://github.com/google-research/google-research/tree/master/scann). Google's open-source ANN library.
- [ANN Benchmarks (ann-benchmarks.com)](https://ann-benchmarks.com/). The canonical ANN comparison site.

## VLM families (chapter 02)

- Li et al. — [BLIP-2 (ICML 2023, arXiv:2301.12597)](https://arxiv.org/abs/2301.12597). Q-Former architecture.
- Alayrac et al. — [Flamingo (NeurIPS 2022, arXiv:2204.14198)](https://arxiv.org/abs/2204.14198). Perceiver Resampler + gated cross-attention.
- Awadalla et al. — [OpenFlamingo (arXiv:2308.01390)](https://arxiv.org/abs/2308.01390). Open re-implementation of Flamingo.
- Laurençon et al. — [IDEFICS2 (arXiv:2405.02246)](https://arxiv.org/abs/2405.02246). Open interleaved-document VLM.
- Liu et al. — [Visual Instruction Tuning / LLaVA (NeurIPS 2023, arXiv:2304.08485)](https://arxiv.org/abs/2304.08485). The projector-family baseline.
- Liu et al. — [LLaVA-1.5 (CVPR 2024, arXiv:2310.03744)](https://arxiv.org/abs/2310.03744). Instruction-mix refinements.
- [LLaVA-NeXT blog (2024-01-30)](https://llava-vl.github.io/blog/2024-01-30-llava-next/). AnyRes dynamic resolution.
- Li et al. — [LLaVA-OneVision (arXiv:2408.03326)](https://arxiv.org/abs/2408.03326). Multi-image + video extensions.
- Li et al. — [LLaVA-NeXT-Interleave (arXiv:2407.07895)](https://arxiv.org/abs/2407.07895). Interleaved contexts.
- Chen et al. — [InternVL (CVPR 2024, arXiv:2312.14238)](https://arxiv.org/abs/2312.14238) + [InternVL 1.5 (arXiv:2404.16821)](https://arxiv.org/abs/2404.16821) + [InternVL 2.5 (arXiv:2412.05271)](https://arxiv.org/abs/2412.05271) + [InternVL 3 (arXiv:2504.10479)](https://arxiv.org/abs/2504.10479). Open 6B vision tower + dynamic tiling.
- Bai et al. — [Qwen-VL (arXiv:2308.12966)](https://arxiv.org/abs/2308.12966). Projector-family VLM with first-class grounding + OCR.
- Wang et al. — [Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191). Native dynamic resolution + M-RoPE.
- Bai et al. — [Qwen2.5-VL (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923). The next-generation Qwen VL.
- Beyer et al. — [PaliGemma (arXiv:2407.07726)](https://arxiv.org/abs/2407.07726) + [PaliGemma 2 (arXiv:2412.03555)](https://arxiv.org/abs/2412.03555). Lean SigLIP-backed fine-tune base.
- Wang et al. — [CogVLM (arXiv:2311.03079)](https://arxiv.org/abs/2311.03079) + [CogVLM2 (arXiv:2408.16500)](https://arxiv.org/abs/2408.16500). The visual-expert bridge.
- Jaegle et al. — [Perceiver IO (arXiv:2107.14795)](https://arxiv.org/abs/2107.14795). Foundational paper for the Perceiver Resampler idea.

## Visual instruction tuning and PEFT (chapter 03)

- Hu et al. — [LoRA (ICLR 2022, arXiv:2106.09685)](https://arxiv.org/abs/2106.09685). The dominant PEFT technique.
- Dettmers et al. — [QLoRA (NeurIPS 2023, arXiv:2305.14314)](https://arxiv.org/abs/2305.14314). 4-bit + LoRA fine-tuning.
- Liu et al. — [DoRA (ICML 2024, arXiv:2402.09353)](https://arxiv.org/abs/2402.09353). LoRA variant with magnitude decomposition.
- Rafailov et al. — [Direct Preference Optimization / DPO (NeurIPS 2023, arXiv:2305.18290)](https://arxiv.org/abs/2305.18290). The preference-tuning technique you hand off to `fine-tuning-engineer`.
- Ethayarajh et al. — [KTO (arXiv:2402.01306)](https://arxiv.org/abs/2402.01306). Alternative preference-optimisation formulation.
- Sun et al. — [RLHF-V (CVPR 2024, arXiv:2312.10665)](https://arxiv.org/abs/2312.10665). Hallucination-reduction fine-tuning for VLMs.
- Yu et al. — [POVID (arXiv:2402.11411)](https://arxiv.org/abs/2402.11411). Preference-data-based hallucination reduction.
- Hugging Face — [`peft`](https://github.com/huggingface/peft) + [`trl`](https://github.com/huggingface/trl). Reference implementations for LoRA / DPO.
- Hugging Face — [VLM fine-tuning cookbooks](https://huggingface.co/docs/transformers/main/model_doc/llava_next#finetuning).

## Open-vocabulary detection (chapter 04)

- Minderer et al. — [OWL-ViT (ECCV 2022, arXiv:2205.06230)](https://arxiv.org/abs/2205.06230). Simple open-vocabulary detection via CLIP-ViT + detection head.
- Minderer et al. — [OWLv2 (NeurIPS 2023, arXiv:2306.09683)](https://arxiv.org/abs/2306.09683). Scaling via web pseudo-labels.
- Liu et al. — [Grounding DINO (ECCV 2024, arXiv:2303.05499)](https://arxiv.org/abs/2303.05499). Cross-modality decoder; phrase-level grounding.
- Ren et al. — [Grounding DINO 1.5 (arXiv:2405.10300)](https://arxiv.org/abs/2405.10300). Pro + Edge variants.
- Cheng et al. — [YOLO-World (CVPR 2024, arXiv:2401.17270)](https://arxiv.org/abs/2401.17270). Real-time open-vocab detection.
- Gu et al. — [ViLD (ICLR 2022, arXiv:2104.13921)](https://arxiv.org/abs/2104.13921). The CLIP-distillation precursor.
- Ravi et al. — [SAM 2 (arXiv:2408.00714)](https://arxiv.org/abs/2408.00714). The segmentation downstream.
- [IDEA-Research — Grounded-SAM / Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-Segment-Anything). The canonical open-vocab segmentation pipeline.
- Gupta et al. — [LVIS (CVPR 2019, arXiv:1908.03195)](https://arxiv.org/abs/1908.03195). The long-tail detection benchmark.
- [Open Images V7 reference](https://storage.googleapis.com/openimages/web/factsfigures_v7.html). Large-scale detection + segmentation benchmark.

## VLM evaluation (chapter 05)

- Yue et al. — [MMMU (CVPR 2024, arXiv:2311.16502)](https://arxiv.org/abs/2311.16502). Academic-reasoning generalist benchmark.
- Yue et al. — [MMMU-Pro (arXiv:2409.02813)](https://arxiv.org/abs/2409.02813). Harder successor.
- Liu et al. — [MMBench (ECCV 2024, arXiv:2307.06281)](https://arxiv.org/abs/2307.06281). Dimension-decomposed VLM capability eval.
- Fu et al. — [MME (arXiv:2306.13394)](https://arxiv.org/abs/2306.13394). Fine-grained yes/no probing.
- Li et al. — [POPE (EMNLP 2023, arXiv:2305.10355)](https://arxiv.org/abs/2305.10355). Object-hallucination benchmark.
- Li et al. — [SEED-Bench (CVPR 2024, arXiv:2307.16125)](https://arxiv.org/abs/2307.16125) + [SEED-Bench-2 (arXiv:2311.17092)](https://arxiv.org/abs/2311.17092). Image + video capability eval.
- Yu et al. — [MM-Vet (arXiv:2308.02490)](https://arxiv.org/abs/2308.02490). Capability-oriented eval + LLM-as-judge.
- Guan et al. — [HallusionBench (CVPR 2024, arXiv:2310.14566)](https://arxiv.org/abs/2310.14566). Image-context hallucination.
- Wang et al. — [AMBER (arXiv:2311.07397)](https://arxiv.org/abs/2311.07397). Hallucination eval across types.
- Liu et al. — [OCRBench (arXiv:2305.07895)](https://arxiv.org/abs/2305.07895). OCR-capability benchmark for VLMs.
- Lu et al. — [MathVista (arXiv:2310.02255)](https://arxiv.org/abs/2310.02255). Visual math reasoning.
- Li et al. — [MVBench (arXiv:2311.17005)](https://arxiv.org/abs/2311.17005) + Fu et al. — [Video-MME (arXiv:2405.21075)](https://arxiv.org/abs/2405.21075). Video-VLM benchmarks.
- [OpenCompass VLMEvalKit](https://github.com/open-compass/VLMEvalKit). The canonical VLM eval harness.
- [Open VLM Leaderboard](https://huggingface.co/spaces/opencompass/open_vlm_leaderboard). Current public rankings.
- [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). Text-side eval reference; architectural model for the VLM harness.

## Datasets referenced across the module

- Lin et al. — [MSCOCO (ECCV 2014, arXiv:1405.0312)](https://arxiv.org/abs/1405.0312). Core detection / captioning dataset.
- Young et al. — [Flickr30k (TACL 2014)](https://aclanthology.org/Q14-1006/). Image-text retrieval benchmark.
- Goyal et al. — [VQAv2 (CVPR 2017, arXiv:1612.00837)](https://arxiv.org/abs/1612.00837). Visual question answering.
- Hudson & Manning — [GQA (CVPR 2019, arXiv:1902.09506)](https://arxiv.org/abs/1902.09506). Compositional VQA.
- Marino et al. — [OK-VQA (CVPR 2019, arXiv:1906.00067)](https://arxiv.org/abs/1906.00067). World-knowledge VQA.
- Schwenk et al. — [A-OKVQA (ECCV 2022, arXiv:2206.01718)](https://arxiv.org/abs/2206.01718). Expanded knowledge VQA.
- Mathew et al. — [DocVQA (WACV 2021, arXiv:2007.00398)](https://arxiv.org/abs/2007.00398). Document VQA.
- Mathew et al. — [InfographicVQA (arXiv:2104.12756)](https://arxiv.org/abs/2104.12756). Infographic VQA.
- Singh et al. — [TextVQA (CVPR 2019, arXiv:1904.08920)](https://arxiv.org/abs/1904.08920). Text-reading VQA.
- Sidorov et al. — [TextCaps (ECCV 2020, arXiv:2003.12462)](https://arxiv.org/abs/2003.12462). Text-aware captioning.
- Masry et al. — [ChartQA (ACL 2022, arXiv:2203.10244)](https://arxiv.org/abs/2203.10244). Chart QA.
- Methani et al. — [PlotQA (WACV 2020, arXiv:1909.00997)](https://arxiv.org/abs/1909.00997). Plot QA.
- Lu et al. — [ScienceQA (NeurIPS 2022, arXiv:2209.09513)](https://arxiv.org/abs/2209.09513). Multimodal scientific QA.
- Krishna et al. — [Visual Genome (IJCV 2017, arXiv:1602.07332)](https://arxiv.org/abs/1602.07332). Scene-graph annotations.
- Yu et al. — [RefCOCO / RefCOCO+ / RefCOCOg (ECCV 2016, arXiv:1608.00272)](https://arxiv.org/abs/1608.00272). Referring expression grounding.
- Schuhmann et al. — [LAION-5B (NeurIPS 2022, arXiv:2210.08402)](https://arxiv.org/abs/2210.08402). Open image-text pretraining corpus.

## Peer-boundary and agent references (chapter 06)

- OpenAI — [Function calling / structured outputs docs](https://platform.openai.com/docs/guides/function-calling). Canonical tool-call contract shape.
- Anthropic — [Claude tool use docs](https://docs.anthropic.com/en/docs/tool-use). Alternative tool-call contract.
- Yao et al. — [ReAct (ICLR 2023, arXiv:2210.03629)](https://arxiv.org/abs/2210.03629). The foundational agent-with-tools pattern.
- Schick et al. — [Toolformer (NeurIPS 2023, arXiv:2302.04761)](https://arxiv.org/abs/2302.04761). Self-supervised tool-use training.
- Patil et al. — [Gorilla (arXiv:2305.15334)](https://arxiv.org/abs/2305.15334). Evaluating tool-use at the agent boundary.
- Shen et al. — [HuggingGPT (arXiv:2303.17580)](https://arxiv.org/abs/2303.17580). VLM-and-tools orchestration pattern.

## Tools, libraries, and leaderboards

- [Hugging Face `transformers`](https://github.com/huggingface/transformers). Reference implementations for every VLM in this module.
- [Hugging Face `peft`](https://github.com/huggingface/peft). PEFT for VLM fine-tunes.
- [Hugging Face `trl`](https://github.com/huggingface/trl). SFT + DPO + PPO.
- [Hugging Face `accelerate`](https://github.com/huggingface/accelerate). Multi-GPU training and inference orchestration.
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes). 4-bit quantisation + QLoRA backbone.
- [FAISS](https://github.com/facebookresearch/faiss). Dense-vector ANN library for retrieval.
- [Weaviate](https://github.com/weaviate/weaviate), [Milvus](https://github.com/milvus-io/milvus), [Qdrant](https://github.com/qdrant/qdrant), [pgvector](https://github.com/pgvector/pgvector). Production vector databases for CLIP-family retrieval.
- [vLLM](https://github.com/vllm-project/vllm). High-throughput VLM serving.
- [SGLang](https://github.com/sgl-project/sglang). Structured LLM / VLM serving.
- [LMDeploy](https://github.com/InternLM/lmdeploy). VLM serving used by InternVL.

## Peer-track and internal cross-references

- [mod-101 chapter 04 — handoff contracts with downstream teams](../mod-101-cv-role-and-perception-stack-architecture/04-handoff-contracts-with-downstream-teams.md).
- [mod-102 chapter 04 — DINOv2 / MAE / contrastive self-supervised pretraining](../mod-102-deep-cv-architectures-and-pretraining/04-self-supervised-pretraining-dinov2-mae-contrastive.md).
- [mod-103 chapter 06 — open-vocabulary detection and segmentation](../mod-103-detection-segmentation-tracking-production/06-open-vocabulary-detection-and-segmentation.md).
- [mod-106 — generative vision and diffusion](../mod-106-generative-vision-and-diffusion/) (downstream — CLIP / SigLIP / T5 as guidance encoders).
- [mod-108 — CV evaluation, robustness, and safety](../mod-108-cv-evaluation-robustness-and-safety/) (downstream — extends chapter 05's discipline to robustness and safety eval).
