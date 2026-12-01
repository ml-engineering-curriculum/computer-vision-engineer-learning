# Research Currency — CVPR / ICCV / ECCV / NeurIPS / ICLR as a Monthly Cadence

## Why this matters

Computer vision is a field where the dominant techniques turn over on the order of **12–24 months**. The 2017 state-of-the-art for object detection (Faster R-CNN) was displaced by one-stage detectors (YOLO v3 / v4) by 2020, by set-prediction transformers ([DETR](https://arxiv.org/abs/2005.12872) / [Deformable DETR](https://arxiv.org/abs/2010.04159) / [DINO](https://arxiv.org/abs/2203.03605)) by 2022, and by [Grounding DINO](https://arxiv.org/abs/2303.05499) / [OWL-ViT](https://arxiv.org/abs/2205.06230) at open-vocabulary scale by 2023. The 2020 segmentation standard (Mask R-CNN) was displaced by [Mask2Former](https://arxiv.org/abs/2112.01527) by 2022 and by [SAM](https://segment-anything.com/) + [SAM 2](https://ai.meta.com/sam2/) at the foundation-model layer by 2024. The 2021 3D reconstruction standard (NeRF) was partly displaced by [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) by 2024. The 2022 image-generation standard (Stable Diffusion 1.5) was displaced by [SDXL](https://arxiv.org/abs/2307.01952), then by [FLUX.1](https://blackforestlabs.ai/), then by newer families each on a 6–12-month cadence.

For a staff CV engineer the implication is operational: **a 12–18-month CV roadmap** (chapter 02) **that was not stress-tested against the paper flow from the field's major conferences will be obsolete in two quarters**. Keeping current is not a hobby; it is **a staff-altitude obligation**. The failure pattern is the staff engineer who was deep on 2022 methods, is still defending the 2022 call in 2026, and is surprised when a new team ships a competitor's model built on 2024 methods the organisation never evaluated.

This chapter operationalises research currency as a **monthly cadence** the staff CV engineer runs for the CV organisation, with four durable artefacts:

1. **The monthly reading list** — a short, curated set of papers read as a group each month, grouped against the organisation's roadmap.
2. **The "what moved this quarter" changelog** — a running quarterly rollup of what the field shifted on and what the organisation should do about it.
3. **The roadmap-input loop** — the formal mechanism by which paper selections become roadmap moves (new row, modified row, killed row).
4. **The reading-group operating template** — the meeting cadence, the pre-read discipline, the note format, the follow-up tracking.

## The five venues and what each is for

The CV field's primary venues:

| Venue | Cadence | Paper deadline | Camera-ready | What it is for |
|---|---|---|---|---|
| [CVPR](https://cvpr.thecvf.com/) | Annual, June | ~ November | ~ March | The dominant CV venue by volume and influence. First-tier CV work lands here. |
| [ICCV](https://iccv.thecvf.com/) | Biennial, October (odd years) | ~ March | ~ August | Second major CV venue; same quality tier as CVPR. |
| [ECCV](https://eccv.ecva.net/) | Biennial, October (even years) | ~ March | ~ August | European CV venue; same tier as CVPR / ICCV. Alternates with ICCV so one of them runs every year. |
| [NeurIPS](https://neurips.cc/) | Annual, December | ~ May | ~ October | ML venue; much of the CV × foundation-models + CV × theory work lands here, especially generative models + VLMs + diffusion. |
| [ICLR](https://iclr.cc/) | Annual, April / May | ~ September | ~ March | ML venue; open-review process; strong overlap with NeurIPS; much of the foundation-models + representation-learning work. |

Secondary venues the staff CV engineer should keep an eye on by vertical:

- [MICCAI](https://miccai.org/) (medical imaging) — [mod-111 chapter 02](../mod-111-cv-verticals-medical-geospatial-industrial/02-medical-imaging-dicom-monai-nnunet.md).
- [IROS](https://www.ieee-ras.org/) / [ICRA](https://www.ieee-ras.org/) (robotics perception) — [mod-110](../mod-110-perception-for-autonomous-systems/).
- [CoRL](https://www.corl.org/) (robot learning) — [mod-110](../mod-110-perception-for-autonomous-systems/).
- [SIGGRAPH](https://www.siggraph.org/) / [SIGGRAPH Asia](https://asia.siggraph.org/) (graphics + generative + 3D) — [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/) + [mod-106](../mod-106-generative-vision-and-diffusion/).
- [IGARSS](https://www.ieee-igarss.org/) (geoscience + remote sensing) — [mod-111 chapter 04](../mod-111-cv-verticals-medical-geospatial-industrial/04-geospatial-remote-sensing-multispectral-change-detection.md).
- [3DV](https://3dvconf.github.io/) (3D vision) — [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/).
- [WACV](https://wacv2025.thecvf.com/) (applications-of-CV) — a solid bellwether for industry-grade CV work.
- [ACL](https://www.aclweb.org/portal/) / [EMNLP](https://2024.emnlp.org/) — sometimes relevant for the VLM side (per [mod-105](../mod-105-vision-language-and-multimodal-models/)).

Plus two preprint channels the field actually reads in real time:

- [arXiv cs.CV](https://arxiv.org/list/cs.CV/recent). The actual publication cadence of CV.
- [Hugging Face Daily Papers](https://huggingface.co/papers) + [Papers With Code](https://paperswithcode.com/) + Twitter / X / Bluesky researcher accounts. Discovery channel for arXiv.

**The staff-altitude practice is to treat arXiv as the real publication channel and the conferences as the curated roll-up.** A paper that lands on arXiv in April, gets cited heavily on X by June, has three open-source reimplementations by July, is at CVPR in June the following year and has been in production at three companies by then. Waiting for the conference is a two-quarter lag the field does not forgive.

## The monthly cadence — operating template

A 60-to-90-minute monthly CV reading group, run by the staff CV engineer (or delegated as the engineer's rotating-chair opportunity for L30 engineers to practice, per chapter 06). The template:

### Pre-meeting (owner: chair — usually the staff engineer)

Two weeks before the meeting:
1. **Curate 3–5 papers** from the last 4 weeks' arXiv cs.CV + Hugging Face Daily Papers + conference acceptances. Don't read more than 5 in a single session; it does not stick.
2. **Tag each paper against the roadmap** — which platform layer / which mod / which production system it might influence. Papers that touch nothing on the roadmap can still be interesting but are deprioritised.
3. **Pre-read triage** — read the abstract + intro + conclusion + figures + results tables; write a 150-word triage note per paper that says *(a) what is the problem, (b) what is the technique, (c) what is the delta over the prior standard, (d) what is the production-grade caveat we care about (compute, data, licensing, reproducibility), (e) does this change our roadmap?*
4. **Pin the 1 or 2 "deep-read" papers** — the papers the group reads in full before the meeting. The other 2–3 are "scan-and-discuss" that the chair walks through.
5. **Invite the right readers.** Not everyone every time — the group that makes sense for a VLM paper is different from the group for a NeRF paper.

### During the meeting

| Time | Activity |
|---|---|
| 10 min | Chair presents the month-in-CV macro view — 2 or 3 sentences per interesting thing not on today's list ("this quarter: Gaussian Splatting speedup papers; two new open-weights VLMs; new SAM-family release"). |
| 20 min | Deep-read paper 1 — one reader presents (not the chair; rotate), 7 min slides, 13 min discussion. |
| 20 min | Deep-read paper 2 — same pattern. |
| 15 min | Scan-and-discuss papers 3–5 — chair walks each in 2–3 minutes, group reacts. |
| 10 min | **Roadmap-input discussion** — of what we just read, what proposes a roadmap move? Nothing on the list each month is a fine outcome; something every month is also a fine outcome. |
| 5 min | Changelog capture — the chair writes 1–2 lines into the quarterly changelog. |

The format is **boringly disciplined on purpose**. The surprise is that a well-run reading group over four or five months **is the difference between a roadmap that defends against the field and one that doesn't**.

### Post-meeting (owner: chair)

1. **Publish the summary** to the CV-org-wide channel + the CV-leadership-channel (where the VP and the engineering manager read), with the triage notes + the roadmap-input line.
2. **Create register-of-decisions items** for any proposed roadmap move (chapter 05 register uses this as a source).
3. **Rotate the chair** — chapter 06 names the chairing rotation as a growth opportunity for L30 → L40 progression.

## The triage rubric — reading at staff altitude without drowning

An L30 reader of a CV paper tries to understand every detail. A staff-altitude reader triages:

1. **Is this a technique I need the shape of, or a technique I need to run myself?** The staff engineer needs the **shape** of most papers (what is the technique, when does it work, what are the gotchas). Running every technique yourself does not scale past 1–2 per quarter. The chapter-06 mentorship cadence is where the staff engineer delegates the run-it-yourself depth to an L30 who is building the depth.
2. **Does this change our roadmap?** The vast majority of papers are interesting but roadmap-neutral. Flag only the ones that propose:
   - A platform-layer shift (new backbone family, new model-registry / monitoring tool, new deployment stack).
   - A capability we don't yet have (new task, new modality, new vertical).
   - A clear improvement over an existing production component that would justify the migration cost.
3. **What is the production-grade caveat?** Papers reported on carefully-curated benchmarks hide many engineering costs. Note:
   - Training data quantity + sourcing + licensing. The DINOv2 recipe ([Oquab et al. 2023](https://arxiv.org/abs/2304.07193)) needs 142M curated images; most organisations don't have that.
   - Inference compute. A method requiring 8× A100 at inference is not in the same category as a method requiring one consumer GPU.
   - Reproducibility. Is there an official implementation + weights? A high-signal reimplementation ([lucidrains](https://github.com/lucidrains), [facebook research](https://github.com/facebookresearch), [huggingface](https://github.com/huggingface))? Or three partial reimplementations with incompatible results?
   - Licensing. Weights released under non-commercial or research-only licence are a hard stop for most commercial products.
4. **What is the scale-and-time delta?** A 2% mAP improvement on COCO that requires 4× the training compute is not interesting. A 0.5% improvement that halves inference cost **is**. Read the ablations for the actual scaling claim.
5. **What is the hype-to-signal ratio?** The field has a known "the paper's claims don't survive community reimplementation" problem. The chapter's concrete practice: **wait two to four weeks after a high-hype paper before putting it on a roadmap**. The reimplementation + re-evaluation cycle usually surfaces the real delta by then.

## The quarterly changelog — "what moved this quarter"

The changelog is a **two-page document** updated once a quarter (end of Q1 / Q2 / Q3 / Q4), covering:

### Section 1 — The technique shifts

A line or two per **technique shift** that showed up in the quarter. Examples (illustrative):

> **Backbones.** No shift. ConvNeXt / Swin / DINOv2 / SigLIP continue as the backbone slate; no new foundation-backbone release pushed the frontier materially this quarter.
>
> **Detection + segmentation.** [DINOv2 + Semantic-SAM](https://arxiv.org/abs/2307.04767)-like adapter pattern: adapting a strong SSL backbone through SAM-style decoding is becoming a usable pattern for open-vocabulary segmentation. Worth a 1-engineer-week probe in Q4.
>
> **3D.** Gaussian Splatting speedups + relightable-GS work from SIGGRAPH; mesh extraction from GS (SuGaR / GOF / 2DGS) now mature enough that the "GS for asset creation" use case is viable, not just "GS for novel-view synthesis." Consider adding a project-103 variant.
>
> **VLMs.** New open-weights Qwen2.5-VL + InternVL3 releases. Per-task delta vs incumbent in our stack: TBD — exercise-04 in [mod-105](../mod-105-vision-language-and-multimodal-models/) is the benchmark probe.
>
> **Generative.** Flux.1-dev remains the open-weights frontier for base T2I; video diffusion (Mochi / CogVideoX / Wan) crossed the threshold where "video generation on an H100" is a workable product surface.

The lines are short and link out. The changelog is not a literature review — it is **the staff engineer's position statement** on what the field moved on.

### Section 2 — The production-impact items

Each technique shift paired with:
- **Which production system it would touch.**
- **Who the owner is** (L30 engineer, or peer team).
- **What the proposed roadmap move is** (new row, modify row, kill row, no action).
- **The kill-switch** — what would make us walk away.

### Section 3 — The handoff items

Items that **belong to a peer track** and should be flagged over the fence:
- Fine-tuning technique shifts → [`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/) (peer, level 30).
- Eval-methodology shifts → [`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/) (peer, level 30).
- VLM-as-tool-for-agent shifts → [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) (peer, level 40).
- Infrastructure-layer shifts (new serving stack, new accelerator family) → [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/) (peer, level 40) + [`ai-infra-performance`](../../../ai-infra-performance-learning/) (peer, level 30).
- AI-security / adversarial-robustness shifts → [`ai-infra-security`](../../../ai-infra-security-learning/) (level 35).

### Section 4 — The industry-direction asks

Items that need **principal-level attention** on direction, not CV-staff decisions:
- Multi-year architectural bets (betting on a specific accelerator family, a specific foundation-model licensing posture, a build-vs-buy call at the company-strategy level).
- Regulatory-landscape shifts (new jurisdictions, new standards) that reach past this role's remit.

The changelog is **the staff engineer's forcing function to translate reading into decisions**. A reading cadence that does not produce changelog entries is reading as a hobby, not reading as program leadership.

## The roadmap-input loop — formalising the connection

The connection between **what we read** and **what we build** is intentional, not implicit. The loop:

1. **Reading group** identifies a paper that proposes a roadmap move.
2. **Chair opens a roadmap-input ticket** in the organisation's standard tracking tool (Linear, Jira, GitHub Projects — adopt the one the org already uses). Fields:
   - Title + paper link + 3-line summary.
   - Proposed roadmap action (new row / modify existing row / kill row / add to monitoring-watch).
   - Owner (named L25–L30 engineer who would run the probe).
   - Probe scope + duration (typically 1–2 engineer-weeks).
   - Pass bar — what result would justify the full roadmap move.
3. **Probe runs** — the named owner spends the budgeted time, writes a **probe report** (same structure as the triage note: what is the technique, what did we measure, what was the production caveat, what is the roadmap recommendation).
4. **Staff CV engineer reviews** the probe report in a 20-minute slot; decides to accept / modify / kill the proposed move. Records decision in the roadmap document (chapter 02) and in the register of decisions.
5. **Changelog updates** reflect the outcome at the next quarterly closing.

This explicit loop is the reason paper-reading at staff altitude produces roadmap moves rather than stale enthusiasm. The loop also **creates L30-engineer growth opportunities** — probe assignments are a natural way for an L30 to practice the staff-altitude "scope a technique, run it, write the report" skill the promotion rubric (chapter 06) expects.

## Reading at depth — one worked example of the triage shape

A worked example of how the chair would read a hypothetical "new open-weight foundation-VLM" paper arriving on arXiv:

- **Problem**: open-weight VLM at the current frontier of MMMU / MMBench.
- **Technique**: slightly bigger LLM backbone, new SigLIP-style vision encoder, modified projector + instruction-tune recipe.
- **Delta**: +3% on MMMU, +5% on DocVQA, matches closed-source Claude / GPT-4V on visual reasoning tasks in the paper's reported metric set.
- **Production caveats**:
  - Weights released under **a non-commercial-only licence** — hard stop for a commercial product.
  - Training data includes **synthetic CoT traces from GPT-4o** — unclear licensing / terms-of-use implication.
  - Inference compute: ~14B parameters, typical quantised-INT4 run is ~10 GB — fits consumer GPUs.
  - Reproducibility: official code + weights released; no community reimplementation yet.
- **Roadmap recommendation**: no immediate move — the licence disqualifies production use; defer to a Q+1 re-read when (a) open-licence reimplementation exists, or (b) the model owner relicenses. **Flag to `fine-tuning-engineer` peer** for the training-recipe side.

This is the entire triage, in ~150 words. It is enough for the roadmap discussion.

## The failure modes

Four failure modes keep catching staff-altitude engineers:

1. **The "reading-list without decisions" failure.** The group meets, reads, discusses, ends. No ticket is filed, no changelog line is written, no roadmap row moves. Within two quarters the group loses attendees; within three it dies. Prevention: **every meeting ends with the changelog line and the roadmap-input decision, even if the decision is "no action"**.
2. **The "staff engineer reads everything, L30s read nothing" failure.** The staff engineer absorbs the field alone and becomes a single point of failure; the L30s do not grow the skill. Prevention: **rotate the chair**; delegate the triage notes; make probing a named L30 growth opportunity. Chapter 06 ties this to the promotion rubric.
3. **The "hype paper driving a 3-month migration" failure.** A paper with strong early reception becomes the basis of a roadmap move; the community reimplementation six weeks later shows the delta is 1%, not 10%; the migration cost is sunk. Prevention: **the 2–4 week lag rule** — don't put a hype paper on the roadmap in its first two weeks. For really big-deal papers, 4 weeks.
4. **The "we only read CVPR papers" failure.** CV is a field where [NeurIPS](https://neurips.cc/) + [ICLR](https://iclr.cc/) carry the foundation-model + diffusion + VLM work; CVPR alone misses half the frontier. Prevention: **cross-venue reading list**; the chair's monthly macro view names the venues that matter for each month's picks.

## The shipping artefact — the cadence operating template

The exercise is a **cadence operating template** — a two-to-three-page document another CV organisation can adopt as the starting point:

- The monthly meeting agenda template.
- The pre-read triage note template.
- The quarterly changelog template (section 1–4 structure).
- The roadmap-input ticket template.
- The chair rotation schedule + the responsibilities of the chair.
- The reading-venue list + the handoff-to-peer-track rules.

The template is the artefact. A specific month's reading list is not the artefact. The chair who inherits the staff seat in six months needs the template, not the back-catalogue.

## Summary

- Research currency is a **staff-altitude obligation**, not a hobby, because the field's techniques turn over on a 12–24-month cadence and the roadmap defends against that cadence.
- The five primary venues ([CVPR](https://cvpr.thecvf.com/), [ICCV](https://iccv.thecvf.com/), [ECCV](https://eccv.ecva.net/), [NeurIPS](https://neurips.cc/), [ICLR](https://iclr.cc/)) + arXiv cs.CV as the real publication channel + vertical venues per mod-110 / mod-111 define the reading scope.
- The operating shape is a **monthly 60–90-minute reading group** with a chair rotation, a disciplined triage rubric (does this change our roadmap? what is the production caveat? what is the hype-to-signal ratio?), and a **quarterly changelog** that produces the staff engineer's position on what the field moved on.
- The **roadmap-input loop** formalises how reading becomes roadmap moves: probe tickets, named L30 owners, probe reports, decisions recorded in the roadmap document (chapter 02) and the register of decisions.
- Four failure modes to prevent: reading-without-decisions, staff-engineer-reads-everything, hype-driven-migrations, mono-venue blind spots.
- Next chapter: cross-audience briefing — how the roadmap + changelog + risk register get re-authored for product, infra, safety / risk, regulator, and executive audiences.
