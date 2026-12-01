# mod-108-cv-evaluation-robustness-and-safety: CV Evaluation, Robustness, and Safety at Product-Launch Rigour

**Estimated effort:** 16 hours.

## Learning objectives

- Design the CV evaluation plan — mAP / AP @ IoU-ranges, panoptic quality, HOTA / MOTA for tracking, FID / KID / CLIPScore / HPSv2 / VBench for generation, MMMU / MMBench / POPE for VLMs — and the uncertainty-reporting discipline (bootstrap CIs, per-class / per-slice breakdowns).
- Ship a robustness suite — common-corruption (ImageNet-C), distribution-shift (ImageNet-A / ImageNet-R, WILDS), adversarial (RobustBench with Foolbox + ART as attack engines) — grounded in NIST AI 100-2 adversarial-ML taxonomy and MITRE ATLAS.
- Ship a demographic / fairness evaluation anchored to NIST FRVT methodology for face-recognition settings, with per-demographic error-rate reporting.
- Author the CV model-card and dataset-card template every CV team adopts — grounded in Mitchell et al. Model Cards and Gebru et al. Datasheets — with CV-specific slices (per-class / per-demographic / per-condition tables, failure-mode gallery, intended-use scope, out-of-distribution flag).
- Coordinate with `model-evaluation-engineer` (peer, level 30) on benchmark / statistical / calibration methodology depth; coordinate with `ai-risk-engineer` (peer, level 25) on packaging the adversarial-robustness + demographic-audit evidence into a risk register.
- Cite the boundary to `ai-eval-engineer` (peer, level 30) on the app-layer VLM evaluation harness.

## Chapters

1. [The CV evaluation mandate](./01-the-cv-evaluation-mandate.md) — why the module exists, the artefacts it ships, the peer handoffs.
2. [Detection, segmentation, and tracking metrics](./02-detection-segmentation-tracking-metrics.md) — mAP / AP@IoU-ranges, Panoptic Quality, MOTA / IDF1 / HOTA.
3. [Generative and vision-language eval metrics](./03-generative-and-vlm-eval-metrics.md) — FID / KID / CLIPScore / HPSv2 / VBench for generation; MMMU / MMBench / POPE for VLMs.
4. [Uncertainty, slices, and significance](./04-uncertainty-slices-and-significance.md) — bootstrap CIs, per-class / per-slice breakdowns, significance tests, calibration (ECE).
5. [Corruption robustness and distribution shift](./05-corruption-robustness-and-distribution-shift.md) — ImageNet-C / -A / -R, WILDS, mCE / relative mCE, OOD flag.
6. [Adversarial robustness — RobustBench, Foolbox, ART, NIST AI 100-2, MITRE ATLAS](./06-adversarial-robustness.md) — threat model, attack / defence library, taxonomy to govern against.
7. [Demographic and fairness evaluation — NIST FRVT and per-demographic reporting](./07-demographic-fairness-and-nist-frvt.md) — FMR / FNMR at operating points, demographic-differential methodology.
8. [Model and dataset cards and the risk-register handoff](./08-model-cards-dataset-cards-and-risk-register-handoff.md) — Mitchell et al. + Gebru et al., CV-specific slices, risk-register fields, boundary to `ai-eval-engineer`.

## Structure

- `01-…md` … `08-…md`: lecture chapters (above).
- `exercises/`: per-exercise prompts.
- `labs/`: long-form hands-on labs (scaffolded).
- `quizzes/`: knowledge checks (scaffolded).
- `resources.md`: external references and curated reading list.

## Position in the curriculum

- **Upstream**: [mod-103 (detection / segmentation / tracking)](../mod-103-detection-segmentation-tracking-production/) supplies the models whose AP / PQ / HOTA numbers this module evaluates; [mod-105 (vision-language models)](../mod-105-vision-language-and-multimodal-models/) supplies the VLMs evaluated by MMMU / MMBench / POPE; [mod-106 (generative vision)](../mod-106-generative-vision-and-diffusion/) supplies the diffusion models evaluated by FID / KID / HPSv2 / VBench; [mod-107 (CV data engineering)](../mod-107-cv-data-engineering-and-synthetic-data/) supplies the slice definitions and Datasheets this module consumes as the eval contract.
- **Downstream**: [mod-109 (compression / edge)](../mod-109-cv-model-compression-and-edge-deployment/) consumes the eval-under-compression discipline this module sets up; [mod-110 (perception for autonomous systems)](../mod-110-perception-for-autonomous-systems/) and [mod-111 (CV verticals — medical / geospatial / industrial)](../mod-111-cv-verticals-medical-geospatial-industrial/) consume the robustness and fairness methodology at vertical depth; [mod-112 (staff scope)](../mod-112-staff-scope-cv-program-leadership/) consumes the model-card / risk-register surface as the governance artefact.
- **Peer handoffs**: benchmark / statistical / calibration methodology depth → `model-evaluation-engineer` (peer, level 30); packaging robustness + demographic-audit evidence into a risk register → `ai-risk-engineer` (peer, level 25); app-layer VLM evaluation harness → `ai-eval-engineer` (peer, level 30).
