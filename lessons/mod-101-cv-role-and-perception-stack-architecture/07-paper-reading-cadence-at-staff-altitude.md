# The Paper-Reading Cadence at Staff Altitude

## Why this matters

Computer vision moves faster than most sub-fields in applied ML. The top-tier venues — CVPR, ICCV, ECCV in CV; NeurIPS, ICML, ICLR for the broader ML backbone that bleeds into CV — publish several thousand papers a year between them, and a non-trivial fraction of those papers end up in production architectures within 6–18 months. The DETR line, the Segment Anything release, the DINOv2 pretraining recipe, the Instant-NGP and 3D Gaussian Splatting families, the SDXL and FLUX diffusion backbones, the Qwen-VL and InternVL VLM releases, all arrived via these venues and reshaped production stacks within a year or two.

A staff-altitude CV Engineer is expected to **maintain currency as a job responsibility**, not a hobby. This chapter sets the cadence. The depth of the program leadership this cadence feeds — multi-team roadmap calls, build-vs-adopt decisions, cross-audience briefings — lives in [`mod-112`](../mod-112-staff-scope-cv-program-leadership). This chapter is the operating-model for how the reading itself happens.

## The venue map

Treat these as the canonical sources, in rough priority:

### Core CV venues

- **[CVPR](https://openaccess.thecvf.com/CVPR)** — Computer Vision and Pattern Recognition. Annually in June. Highest-volume CV venue. Full proceedings open-access via the CVF.
- **[ICCV](https://openaccess.thecvf.com/ICCV)** — International Conference on Computer Vision. Biennial (odd years), October / November.
- **[ECCV](https://openaccess.thecvf.com/ECCV)** — European Conference on Computer Vision. Biennial (even years), August / October.

All three are open-access via the [CVF Open Access portal](https://openaccess.thecvf.com/). Download PDFs; do not rely on arXiv-only copies when the CVF version exists (the CVF version is the version of record).

### Broader ML venues (the backbone)

- **[NeurIPS](https://neurips.cc/)** — Conference on Neural Information Processing Systems. December. [Proceedings via papers.neurips.cc](https://papers.neurips.cc/) and [OpenReview](https://openreview.net/group?id=NeurIPS.cc).
- **[ICML](https://icml.cc/)** — International Conference on Machine Learning. July. [Proceedings via proceedings.mlr.press](https://proceedings.mlr.press/) and [OpenReview](https://openreview.net/group?id=ICML.cc).
- **[ICLR](https://iclr.cc/)** — International Conference on Learning Representations. April / May. [Proceedings and open reviews via OpenReview](https://openreview.net/group?id=ICLR.cc).

A good fraction of CV foundation-model work (self-supervision, scaling laws, multimodal pretraining, generative backbones) lands at NeurIPS / ICML / ICLR, not CV venues.

### Adjacent venues worth tracking

- **[SIGGRAPH / SIGGRAPH Asia](https://www.siggraph.org/)** — the home of 3D vision, inverse rendering, NeRF and Gaussian-Splatting developments on the graphics side; relevant to `mod-104` and `mod-106`.
- **[WACV](https://openaccess.thecvf.com/WACV)** — Winter Conference on Applications of Computer Vision. Applied CV emphasis.
- **[3DV](https://3dvconf.github.io/)** — 3D Vision conference. Focused 3D work.
- **[MICCAI](https://www.miccai.org/)** — Medical Image Computing and Computer-Assisted Intervention. The medical-imaging venue (`mod-111`).
- **[ICRA, IROS, RSS](https://www.ieee-ras.org/)** — robotics venues; relevant perception work lands here when it is controls-integrated (`mod-110`).
- **[Workshops](https://openaccess.thecvf.com/)** — the workshop tracks of CVPR / ICCV / ECCV publish focused work that often predicts the next year's main-conference topic. Co-located challenges (nuScenes, Waymo, Robust Vision) are signal-rich.

### Industry venues the role tracks

- **[arXiv cs.CV](https://arxiv.org/list/cs.CV/recent)** — the pre-print firehose. You cannot read all of it. Scan selectively.
- **Lab research blogs** — [Google DeepMind](https://deepmind.google/research/), [Meta FAIR](https://ai.meta.com/research/), [NVIDIA Research](https://research.nvidia.com/), [Microsoft Research](https://www.microsoft.com/en-us/research/), [Apple Machine Learning Research](https://machinelearning.apple.com/), [Anthropic](https://www.anthropic.com/research), [OpenAI](https://openai.com/research), [Stability AI](https://stability.ai/news), [Hugging Face](https://huggingface.co/blog). Lab blogs often announce the usable artefact (weights + code + model card) that a paper is really about.
- **Safety / regulatory bodies** — [NIST AI 100-1 / 100-2](https://www.nist.gov/itl/ai-risk-management-framework), [MITRE ATLAS](https://atlas.mitre.org/), [FDA GMLP guidance](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles), [EU AI Act guidance](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai). Not papers, but part of the reading.

## The operating cadence

A sustainable cadence looks like this. Adjust rates, not kinds.

### Daily (~15 min)

- Scan [arXiv cs.CV new submissions](https://arxiv.org/list/cs.CV/recent) and [Hugging Face Daily Papers](https://huggingface.co/papers). Note 3–5 titles that touch an active or soon-active area of your team's work. Save to an inbox tool (Zotero, Readwise, a flat markdown file, Papers with Code — whatever you will actually open).
- Read abstracts only. The job at this frequency is *selection*, not depth.

### Weekly (~90 min)

- Read two papers deeply from the week's inbox. Deep here means: understand the problem framing, the key method novelty, the experimental protocol, the headline claim, the one evidence table that supports it, and the honest limitations.
- Keep a running note per paper: what it changes, what it does not, and whether to re-visit. The Feynman "if you can't explain it in two paragraphs you don't understand it" test is a good quality bar.
- Share one paper per week to the team channel with a two-paragraph précis. Over a year this is 50 papers your team sees because you did.

### Per-conference (~1 day, 3× a year)

The major venue droughts: January / June / December. Block a focused day per big conference:

- Skim the full-paper titles + abstracts for the venue. A spreadsheet, a Zotero collection, or [paperswithcode's conference views](https://paperswithcode.com/conferences) scales this.
- Mark ~30 papers to read abstracts on; mark ~10 to read in depth.
- Watch the oral-session recordings on the conference YouTube channel (CVPR, NeurIPS, and ICLR post orals and some workshops publicly) — often the best signal-to-noise per hour.
- Produce a one-page "what shipped at $CONFERENCE" summary for the team: three paragraphs per theme (backbones, detection / segmentation, 3D, VLM, generative, eval, safety).

### Quarterly (~half day)

- Review the team's shipped-vs-planned architecture against the past quarter's papers. Ask: "Is anything we're still shipping now obsolete-by-paper? Is anything in the roadmap already better addressed by a published artefact we should adopt instead of build?" This is how reading cadence feeds `mod-112`'s build-vs-adopt call.

### Yearly

- Author a "state of CV, as the perception-track owner sees it" memo for your leadership. Two pages. What shifted this year, what is likely to shift next year, where the team should invest, where the team should divest.

## Reading strategies

A few tactics the role is expected to use:

### Follow the lineage, not just the paper

Most important CV work is a *line*: Mask R-CNN → Panoptic FPN → Mask2Former → OneFormer; DETR → Deformable DETR → DINO-DETR → DINOv2-DETR; NeRF → Instant-NGP → 3D Gaussian Splatting → 3DGS variants; CLIP → SigLIP → EVA-CLIP. Reading one paper in a line without context is often confusing; reading two or three gives you the method's actual arc.

### Prioritise releases with weights

A paper that releases weights + training code + inference code + a model card is *radically* more useful than one that only releases a PDF. The CV community has a strong norm of releasing on [Hugging Face Hub](https://huggingface.co/models?pipeline_tag=image-classification), [GitHub](https://github.com/), [paperswithcode](https://paperswithcode.com/). Use this signal.

### Sanity-check the experimental protocol

Staff altitude means *not* trusting a headline mAP. Check:

- Is the evaluation on the standard benchmark (COCO, LVIS, ADE20K, nuScenes, Waymo, MMMU, VBench), or on a custom protocol that is hard to reproduce?
- Are the comparison baselines current and well-tuned, or cherry-picked old numbers?
- Does the paper report per-slice tables, or only aggregates? Modern reviewing standards push for bootstrap CIs, which make statistical significance claims easier to parse.
- Is there a working robustness or distribution-shift evaluation (ImageNet-C / R / A, WILDS, RobustBench)?
- Does the paper report the compute footprint honestly? "80 A100-days on an undisclosed dataset" is a different story than "MobileNet-scale."

`mod-108` turns this reflex into a formal evaluation-review rubric the team runs on every candidate adoption.

### Distinguish "paper is interesting" from "team should adopt"

Papers can be worth discussing even when they are not worth adopting; adoption is a separate decision with a separate cost model (data, retraining, re-eval, re-deploy, re-doc, cross-team coordination). `mod-112` covers the build-vs-adopt framing in depth. The reading cadence is upstream of that decision, not the same as it.

## Making it stick

The two failure modes:

- **"I'll read it later."** Later does not come. Block the daily and weekly time on your calendar; put the quarterly review on your team's roadmap-planning template; treat the yearly memo as a performance-review artefact.
- **"I'll just skim everything."** Skimming is the daily cadence. Deep reading has to happen twice a week minimum. Depth is where the compounding happens.

A tenured staff engineer who has sustained this cadence for three years reads maybe 100 papers deeply, 1,000 abstracts, watches ~30 hours of conference oral sessions, and has an institutional memory of the field that the rest of the organisation will consult for free. That is the unglamorous mechanism behind "deep technical judgement."

## Summary

- CVPR / ICCV / ECCV + NeurIPS / ICML / ICLR + SIGGRAPH / WACV / 3DV / MICCAI / ICRA are the canonical venues. All ML-adjacent venues matter when CV foundation work lives there.
- The cadence is daily scanning, weekly deep reads, per-conference focused days, quarterly adopt-vs-build reviews, yearly state-of-field memos.
- Lab blogs and release artefacts (weights + code + model card on Hugging Face / GitHub) are a strong signal; follow the lineage, not single papers.
- Sanity-check experimental protocols — slice tables, robustness evaluations, compute footprint — as a habit. Papers you cannot replicate are not evidence.
- Reading cadence feeds the staff-scope program decisions in `mod-112`. Both are job responsibilities, not hobbies.
