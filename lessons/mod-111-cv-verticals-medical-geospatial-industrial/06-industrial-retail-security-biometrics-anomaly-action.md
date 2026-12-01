# Industrial / Retail / Security CV — Face Recognition (NIST FRVT), Re-Identification, Anomaly Detection, Action Recognition

## Why this matters

Industrial, retail, and security CV covers the broadest + most heterogeneous bucket in this module: factory-floor defect inspection, warehouse-robot vision, retail shelf analytics, grocery self-checkout, access-control biometrics, physical-security perimeter monitoring, loss prevention, after-hours intruder detection. Each sub-vertical has its own dataset landscape and SLO, but four engineering primitives recur so often that mastering them is the leverage of this vertical:

1. **Anomaly detection** — "flag what doesn't look normal" when defect / intruder / event samples are too rare or too diverse to supervise. PatchCore / PaDiM / Reverse Distillation on MVTec-AD-shaped tasks.
2. **Person re-identification (re-ID)** — "same person across cameras" for retail flow, security track continuity, store analytics.
3. **Face recognition** — "match a face against a watchlist / enrolled identity" for access control, loss prevention, watchlist alerts. Subject to the NIST FRVT reporting discipline and the Article-5 / Annex-III EU AI Act regime (chapter 07).
4. **Action recognition** — "did the person pick up / put down / shoplift / fall / fight / loiter". Kinetics-pretrained backbones, SlowFast / VideoMAE / X3D, deployed over multi-camera streams.

All four live inside a shared **operator-in-the-loop** review architecture: the model's output is an alert, a human confirms or rejects, the confirm / reject becomes a label, the loop closes. Failure mode: shipping these systems **without the human loop** — auto-locking a door on a face-recognition mismatch, auto-flagging shoplifting with no operator review, auto-triggering a security response on an action-detection alert. The role of the staff CV engineer is to **design the model such that the operator can do their job**, not to replace the operator.

This chapter walks the four primitives, the datasets + libraries, the evaluation discipline specific to each, and the operator-loop architecture.

## Anomaly detection — the industrial / retail primitive

The setup: manufacturing lines produce thousands of normal parts per day; defects are rare, varied, and often novel. A supervised classifier needs labelled examples of every defect class the line can produce, and the line manager knows about the defects the model was trained on but not the one that will cause the next recall. Anomaly detection reframes the problem: **learn only what "normal" looks like; flag anything that is not that**.

### The MVTec family of benchmarks

[MVTec Anomaly Detection (MVTec AD)](https://www.mvtec.com/company/research/datasets/mvtec-ad) ([Bergmann et al., CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_CVPR_2019_paper.pdf)) is the reference industrial-defect benchmark:

- 15 categories (10 object classes, 5 texture classes).
- ~3,600 training images (all normal).
- ~1,700 test images (normal + defective, with pixel-level anomaly masks).
- Defect types: scratch, dent, missing part, misalignment, contamination, etc.

[MVTec LOCO AD](https://www.mvtec.com/company/research/datasets/mvtec-loco) extends with **logical anomalies** (an object is present but in the wrong configuration — correct components, wrong arrangement), and [VisA](https://github.com/amazon-science/spot-diff) ([Zou et al., ECCV 2022](https://arxiv.org/abs/2207.14315)) adds another 12 object categories with a more difficult evaluation.

**Every industrial / retail anomaly-detection paper in the last five years benchmarks on MVTec.** Numbers to internalise: top-tier methods achieve near-perfect image-level AUROC on MVTec; the harder metrics are pixel-level AUROC, per-region PRO (Per-Region Overlap), and generalisation to unseen categories.

### Three methods to know

**[PaDiM — Patch Distribution Modeling](https://arxiv.org/abs/2011.08785)** ([Defard et al., ICPR 2021](https://arxiv.org/abs/2011.08785)).

- Extract per-patch features from a pre-trained CNN (ResNet / WideResNet / EfficientNet).
- Fit a **multivariate Gaussian per patch position** over the training (normal) images.
- At inference, compute the Mahalanobis distance of each test patch from its position's distribution.
- Pixel-level anomaly map = Mahalanobis distances; image-level score = max.

Strengths: training is a closed-form mean + covariance fit (fast, no SGD); interpretable; robust.

Weaknesses: memory scales with image size × feature dim × patch count; requires alignment of patch positions across training + test images (works on category-specific lines, fails on misaligned inputs).

**[PatchCore](https://arxiv.org/abs/2106.08265)** ([Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)).

- Extract per-patch features from a pre-trained backbone.
- Build a **coreset memory bank** of representative "normal" features (via greedy coreset selection).
- At inference, each test patch is scored by distance to the nearest neighbour in the memory bank.
- Dominates MVTec AD leaderboards as the strongest classical anomaly-detection method.

Strengths: state-of-the-art accuracy; no alignment assumption; the coreset makes inference tractable.

Weaknesses: inference requires k-NN lookup against the memory bank (fast with FAISS, not free); memory bank size is a hyperparameter.

**[Reverse Distillation](https://arxiv.org/abs/2201.10703)** ([Deng & Li, CVPR 2022](https://arxiv.org/abs/2201.10703)).

- Train a student decoder to reconstruct the teacher's multi-level feature maps on normal images.
- At inference, student failure on an anomalous region = distillation gap = anomaly.
- Variants extend with multi-scale ([RD4AD](https://arxiv.org/abs/2201.10703) is the original, [EfficientAD](https://arxiv.org/abs/2303.14535) is a faster descendent).

Strengths: strong accuracy; no memory bank; single-forward-pass inference; competitive with PatchCore on many benchmarks; well-suited to real-time deployment.

Weaknesses: training is more involved; requires choosing the teacher-student pair carefully.

### Anomalib — the default open-source library

[Anomalib](https://github.com/openvinotoolkit/anomalib) (OpenVINO Toolkit; Apache-2.0) is the production-ready library for image anomaly detection. It implements PaDiM, PatchCore, RD4AD, EfficientAD, FastFlow, CFlow, GANomaly, DSR, and others in a common PyTorch Lightning + TensorBoard pipeline, with ONNX / OpenVINO / TensorRT export, standard MVTec / VisA / MVTec LOCO dataloaders, and benchmark reproduction scripts. It is the **default starting point** for any new industrial anomaly-detection work.

```python
from anomalib import TaskType
from anomalib.data import MVTec
from anomalib.models import Patchcore
from anomalib.engine import Engine

datamodule = MVTec(category="bottle")
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"])

engine = Engine(task=TaskType.SEGMENTATION, max_epochs=1)
engine.fit(model=model, datamodule=datamodule)
metrics = engine.test(model=model, datamodule=datamodule)
```

For a production deployment pipeline: Anomalib → ONNX → ONNX Runtime / OpenVINO (CPU edge) or TensorRT (GPU edge); the [mod-109](../mod-109-cv-model-compression-and-edge-deployment/) stack applies directly.

### Evaluation for anomaly detection

- **Image-level AUROC**: is the image anomalous or not.
- **Pixel-level AUROC**: for each pixel, is it in an anomalous region.
- **PRO (Per-Region Overlap)**: averaged overlap of predicted anomaly regions with ground-truth defect regions; penalises over-prediction more fairly than pixel AUROC.
- **F1max**: the best F1 across thresholds — the operating-point metric for deployment.
- **FPR@TPR=0.95**: the false-positive rate when the model recalls 95% of true anomalies — the operationally relevant number for alert-triage systems.

### The deployment reality

Industrial anomaly-detection models deploy to:

- **Edge-camera inline inspection** — per-part, in-line with the production flow, at a frame rate tied to line speed; [mod-109](../mod-109-cv-model-compression-and-edge-deployment/)'s ONNX / TensorRT / OpenVINO + Jetson / NUC / Industrial PC stack applies.
- **Cloud batch inspection** — periodic quality audits on photos from the line.
- **Hybrid** — edge produces candidate alerts; cloud verifies with a heavier model.

The production practice is a **threshold tuned for the per-line cost-of-false-positive vs cost-of-false-negative**: a false positive is a stopped line and wasted part; a false negative is a shipped defect. The CV engineer produces the threshold-vs-error curve; the line manager picks the operating point.

## Person re-identification (re-ID)

Re-identification is the task of matching **the same person across different cameras / times / viewpoints** given a query image. The output is a ranked list of gallery images by similarity. It is the backbone of multi-camera analytics (retail flow, security tracking, forensic search) and composes with the tracking primitives from [mod-103 chapter 04](../mod-103-detection-segmentation-tracking-production/).

### The benchmark landscape

- **[Market-1501](https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html)** ([Zheng et al., ICCV 2015](https://arxiv.org/abs/1510.08484)). 32,668 images of 1,501 identities, 6 cameras. The baseline re-ID benchmark.
- **[DukeMTMC-reID](https://exposing.ai/duke_mtmc/)** — large, but **withdrawn due to consent concerns**; cite the retraction.
- **[CUHK03](https://www.ee.cuhk.edu.hk/~xgwang/CUHK_identification.html)** — 13,164 images of 1,360 identities.
- **[MSMT17](https://www.pkuvmc.com/dataset.html)** ([Wei et al., CVPR 2018](https://arxiv.org/abs/1711.08565)). 126,441 images of 4,101 identities, 15 cameras — larger and more realistic.
- **[LTCC (Long-Term Cloth-Changing)](https://naiq.github.io/LTCC_Perosn_ReID.html)** — explicit cloth-change variation.
- **[OccludedDukeMTMC](https://github.com/lightas/Occluded-DukeMTMC-Dataset)** / **[Occluded-REID](https://ieeexplore.ieee.org/document/8784803)** — occlusion-focused.

### The dominant method shape

A re-ID model is a feature extractor: image → fixed-length embedding. Retrieval is a similarity search over a gallery of embeddings; evaluation is rank-k accuracy + mAP.

Modern pipelines:

- **Backbone**: ResNet-50 / IBN-Net / OSNet / Transformer (ViT, TransReID). Pretrained on ImageNet or on a large person-image corpus.
- **Pooling**: global average pooling + BN neck; some variants use attention pooling.
- **Loss**: a mix of triplet loss (push same-ID embeddings together, push different-ID apart) + ID classification loss (cross-entropy over training identities as classes) + centre loss. The [strong-baseline](https://github.com/michuanhaohao/reid-strong-baseline) ([Luo et al., CVPRW 2019](https://arxiv.org/abs/1903.07071)) is the canonical recipe.
- **Augmentation**: random erasing, random cropping, colour jitter, cutout. Augmentation is heavy in re-ID because the task has severe cross-camera distribution shift.

**[TransReID](https://arxiv.org/abs/2102.04378)** ([He et al., ICCV 2021](https://arxiv.org/abs/2102.04378)) and later transformer-based re-ID (e.g. [PASS](https://arxiv.org/abs/2203.03931), [SOLIDER](https://arxiv.org/abs/2303.17602)) are now the state of the art on most benchmarks.

### Libraries

- **[torchreid](https://github.com/KaiyangZhou/deep-person-reid)** ([Zhou et al.](https://kaiyangzhou.github.io/deep-person-reid/)). Mature PyTorch re-ID library with pre-trained models and most benchmark dataloaders.
- **[OpenUnReID](https://github.com/open-mmlab/OpenUnReID)** — unsupervised + domain-adaptation re-ID.
- **[fast-reid](https://github.com/JDAI-CV/fast-reid)** (JD-AI Lab) — production-oriented implementation.
- **[ReID-Survey](https://github.com/mangye16/ReID-Survey)** — tracks the SOTA.

### The known failure modes

- **Cross-camera illumination / colour shift**: the single biggest source of cross-camera degradation. Camera-specific colour calibration or colour-jitter augmentation mitigates.
- **Cloth change**: the dominant bug of real-world long-term re-ID. If the task is multi-day tracking, cloth-change-robust models and longer-term features (body shape, gait) matter; otherwise accept the limitation.
- **Occlusion**: partial visibility is common in dense scenes. Occlusion-aware re-ID (e.g. part-based matching) mitigates.
- **Pose variation**: front vs back views of the same person are much harder to match than two front views.
- **Low-resolution + motion blur**: deployed cameras are not the training dataset's cameras. Measure and report per-resolution accuracy.

### Evaluation and deployment reality

- **Rank-k accuracy + mAP** at a defined gallery size.
- **Cross-camera CMC** (cumulative match characteristic) curve per camera pair — catches cameras that systematically fail.
- **Fairness slicing**: per-demographic (sex, skin tone, age-band, clothing style) and per-camera.

Re-ID is a **retrieval** problem; the threshold is set by the downstream application — a loss-prevention workflow is OK with a wider rank window because the operator sees the top-5 and picks; an automated handoff to another camera needs tighter precision.

## Face recognition — NIST FRVT reporting is the floor

The deep CV craft of face recognition has converged on well-known embedders — [ArcFace](https://arxiv.org/abs/1801.07698) ([Deng et al., CVPR 2019](https://arxiv.org/abs/1801.07698)), [CosFace](https://arxiv.org/abs/1801.09414), [MagFace](https://arxiv.org/abs/2103.06627), [AdaFace](https://arxiv.org/abs/2204.00964) — trained with margin-softmax losses on web-scraped face datasets (MS-Celeb-1M-derived, WebFace42M), producing embeddings whose cosine similarity is thresholded to make a match. Open implementations: [InsightFace](https://github.com/deepinsight/insightface) is the reference library. **The modelling is not the hard part.** The hard parts are three things:

1. **The dataset itself is often uncleared** — MS-Celeb-1M is retracted but still widely cited; [VGGFace2](https://arxiv.org/abs/1710.08092), [CASIA-WebFace](https://arxiv.org/abs/1411.7923), [WebFace42M](https://arxiv.org/abs/2103.04098) have their own consent and licensing concerns. The CV engineer must verify the dataset's licensing and consent status before training.
2. **The regulatory regime is the strictest of any CV application** — biometric data is specifically called out in EU AI Act Article 5 (prohibited practices), Article 6 + Annex III (high-risk), GDPR Article 9 (special category), [US state biometric laws](https://www.ncsl.org/technology-and-communication/state-biometric-privacy-laws) (Illinois BIPA, Texas CUBI, Washington), and GMLP where the face-recognition capability is in a medical device.
3. **The evaluation discipline is the NIST FRVT methodology** — per-demographic, per-operating-point, with FMR / FNMR / FTE. A face-recognition system without this report is not shippable to a regulator, an enterprise security customer, or many other markets.

### The deep CV craft — brief

The engineering recipe for a face-recognition system (at working depth):

1. **Face detection + alignment**: RetinaFace or SCRFD detects + landmarks; the face is cropped + aligned via affine warp on the 5 reference landmarks to canonical geometry.
2. **Embedding**: ArcFace / CosFace / AdaFace — ResNet-50 / ResNet-100 backbone, margin-based loss, trained on a filtered face-image corpus.
3. **Matching**: cosine similarity, threshold tuned to the operating point.
4. **Liveness / anti-spoofing**: separate head or model (chapter 06 does not cover deeply; the real-world production system has one).

Libraries: [InsightFace](https://github.com/deepinsight/insightface) (recommended; MIT-licensed), [`face_recognition`](https://github.com/ageitgey/face_recognition) (based on dlib, limited), [DeepFace](https://github.com/serengil/deepface) (wraps many models).

### The NIST FRVT reporting discipline

[Mod-108 chapter 07](../mod-108-cv-evaluation-robustness-and-safety/07-demographic-fairness-and-nist-frvt.md) walks the methodology at depth; chapter 06 of this module is where the practitioner applies it as the shipping floor for any face-recognition product. Summarised:

- **Fix the operating point**: typical defaults are `FMR = 10^-4` or `10^-6` depending on the application's security requirement. The FMR is the false-match rate (how often a non-mated pair scores above threshold); the FNMR is the false-non-match rate. Both are reported at a specified FMR.
- **Enumerate demographic groups**: at minimum sex (male / female), skin tone (Monk Skin Tone preferred over Fitzpatrick), age-band (child / young adult / adult / senior). NIST FRVT uses country-of-birth as a proxy; many enterprises have access to a more direct attribute. If you don't have ground-truth demographics, label a subset or use open datasets ([FairFace](https://arxiv.org/abs/1908.04913), [BUPT-Balancedface](https://arxiv.org/abs/1812.00194), [BFW](https://arxiv.org/abs/2002.06483), [RFW](https://arxiv.org/abs/1812.00194)) as external validation.
- **Build mated and non-mated pairs within each group**.
- **Report FMR and FNMR per group, per operating point**.
- **Report demographic differentials** — the max/min ratio and the absolute difference.
- **Report intersectionally** — sex × skin tone is almost always a larger differential than either marginal.
- **Report FTE / FTA per group** — failure to enrol is a demographic issue if it concentrates in one group.

### 1:1 vs 1:N — different numbers

- **1:1 verification** — "is this person X?". FMR + FNMR at a threshold.
- **1:N identification** — "who is this person? / is this person in the watchlist?". FPIR (False-Positive Identification Rate) + FNIR (False-Negative Identification Rate) across a gallery size. **1:N is strictly harder than 1:1** at the same security requirement because the match operates against N candidates instead of 1; the FMR scales with N.

### The Buolamwini & Gebru / Raji & Buolamwini literature

Internalise:

- [Buolamwini & Gebru, "Gender Shades" (FAT* 2018)](http://proceedings.mlr.press/v81/buolamwini18a.html). Commercial gender-classification APIs had error-rate differentials up to 34 pp across skin-tone × gender intersections.
- [Raji & Buolamwini, "Actionable Auditing" (AIES 2019)](https://doi.org/10.1145/3306618.3314244). Follow-up measuring commercial response.
- [NIST FRVT Part 3 — Demographic Effects (NISTIR 8280, 2019)](https://doi.org/10.6028/NIST.IR.8280). The federal-grade reference.
- [NIST FATE in Face Recognition — ongoing](https://pages.nist.gov/frvt/html/frvt_demographics.html).

A face-recognition product shipped without this reporting is **professionally indefensible** today, regardless of the deployment context. The CV engineer refuses to ship without it.

### Enterprise deployment reality

- **Access control**: 1:1 verification against an enrolled template. Operating point at `FMR = 10^-4` to `10^-6`.
- **Watchlist alerting**: 1:N against a small (hundreds to thousands) watchlist. Operating point tuned to FPIR; every alert reviewed by an operator before action.
- **Real-time remote identification in public spaces**: prohibited in the EU under AI Act Article 5 outside narrow law-enforcement exceptions. Chapter 07 walks the regime.
- **Retail loss-prevention**: tightly regulated in many US states (Illinois BIPA); subject to consent requirements; the lawful basis is often the limiting factor, not the model.

## Action recognition

Action recognition classifies an activity in a video clip ("picking up", "putting down", "running", "fighting", "falling"). It is the primary CV primitive for retail analytics, suspicious-behaviour alerting, and safety / falls detection.

### The dataset landscape

- **[Kinetics-400 / 600 / 700](https://github.com/cvdfoundation/kinetics-dataset)** ([Carreira & Zisserman, CVPR 2017](https://arxiv.org/abs/1705.07750); [Kinetics-700 2020](https://arxiv.org/abs/2010.10864)). The standard pre-training corpus; 400 / 600 / 700 action classes; hundreds of thousands of clips.
- **[Something-Something V2](https://developer.qualcomm.com/software/ai-datasets/something-something)** — fine-grained temporal relations; "pretending to put X next to Y" vs "actually putting X next to Y".
- **[AVA](https://research.google.com/ava/)** — spatiotemporal action detection with person-boxes and per-person action labels over 15-minute clips.
- **[Charades](https://prior.allenai.org/projects/charades)** — home-activity recognition.
- **[HMDB51](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/)** / **[UCF101](https://www.crcv.ucf.edu/data/UCF101.php)** — older benchmarks.
- **[EPIC-KITCHENS](https://epic-kitchens.github.io/)** — first-person kitchen-activity recognition.

### The dominant architectures

- **[SlowFast](https://arxiv.org/abs/1812.03982)** ([Feichtenhofer et al., ICCV 2019](https://arxiv.org/abs/1812.03982)) — dual-pathway 3D CNN; the long-standing production baseline.
- **[VideoMAE](https://arxiv.org/abs/2203.12602)** / **[VideoMAE V2](https://arxiv.org/abs/2303.16727)** — masked-autoencoder video pretraining; strong transfer.
- **[X3D](https://arxiv.org/abs/2004.04730)** — small-footprint video CNN family.
- **[MViT / MViTv2](https://arxiv.org/abs/2104.11227)** — multiscale video transformer.
- **[TimeSformer](https://arxiv.org/abs/2102.05095)** — decoupled space-time attention.
- **[VideoSwin](https://arxiv.org/abs/2106.13230)** — Swin for video.
- **[Hiera](https://arxiv.org/abs/2306.00989)** — hierarchical ViT with video support.
- **[InternVideo / InternVideo2](https://arxiv.org/abs/2403.15377)** — large open video FMs.

Libraries: [PyTorchVideo](https://pytorchvideo.org/) wraps SlowFast / X3D / MViT / TimeSformer; [MMAction2](https://github.com/open-mmlab/mmaction2) is the MMLab-family's action-recognition framework; [VideoMAE](https://github.com/MCG-NJU/VideoMAE) ships its own training stack.

### The deployment reality

Action recognition in production:

1. **Does not run on the whole video** — it runs on cropped tracks (per-person). Upstream is a person detector + tracker ([mod-103 chapter 04](../mod-103-detection-segmentation-tracking-production/)); downstream is the action recogniser on the per-track clip. This is the AVA-style spatiotemporal setup in production.
2. **Operates on short windows** — typically 16–64 frames (0.5–2 seconds). For long-duration activities (loitering, meeting) the detection is aggregated across windows.
3. **Is not reliable as a standalone alert** — the false-positive rate on open-vocabulary action classes in cluttered retail / security scenes is operationally high. The production pattern is: model proposes; operator confirms; action is logged.
4. **Is often fine-tuned on a per-site vocabulary** — "pick up", "put down", "sit", "stand", "kneel", "fall" in a narrow retail / security vocabulary, with a small per-site labelled set.

### Evaluation specific to action recognition

- **Clip-level top-1 / top-5 accuracy** on held-out clips.
- **Per-class F1** at a deployed threshold — some classes are rare and the per-class performance matters more than the aggregate.
- **Per-camera / per-site performance** — scenes are not iid.
- **Temporal segment detection** metrics ([Detection mAP](https://arxiv.org/abs/1705.09554)) for localisation.
- **Fairness slicing** — same discipline as face / re-ID.

## The operator-in-the-loop architecture

The common thread across all four primitives is the **operator-in-the-loop** design:

```
                   ┌─────────────────────────────────┐
sensor / camera ──▶│ detector / tracker              │
                   │ (yolov8 / detr / strongsort)    │
                   └────────────┬────────────────────┘
                                │
                                ▼
                   ┌─────────────────────────────────┐
                   │ task head                       │
                   │ (anomaly / re-id / face / action)│
                   └────────────┬────────────────────┘
                                │
                                ▼
                   ┌─────────────────────────────────┐
                   │ alert policy                    │
                   │ (threshold + confidence + rate) │
                   └────────────┬────────────────────┘
                                │
                                ▼
                   ┌─────────────────────────────────┐
                   │ operator UI                     │
                   │ (video clip + context + action) │
                   └────────────┬────────────────────┘
                                │
                                ▼
                   ┌─────────────────────────────────┐
                   │ operator decision               │
                   │ (confirm / reject / escalate)   │
                   └────────────┬────────────────────┘
                                │
                                ▼
                   ┌─────────────────────────────────┐
                   │ feedback + logging              │
                   │ (used as label for retraining)  │
                   └─────────────────────────────────┘
```

Load-bearing design choices:

- **Alert policy is engineering, not modelling**. The threshold is set to a target false-alert rate per shift per operator — "no more than N false alerts per hour per operator" is a concrete SLO. The model's precision-vs-recall curve is read against the operator's attention budget. Too many alerts and the operator stops looking; too few alerts and the system under-protects.
- **Context in the UI is as important as the alert itself**. An operator confronted with "shoplifting at camera 4" ignores it; an operator shown a 5-second clip with annotated boxes, the item in question, and the tracked person's time-in-store gets a useful decision in 3 seconds.
- **Feedback is the labelling loop**. Confirmed / rejected events are gold labels for the next retraining. The data-ingestion pipeline from the operator UI to the training set is a critical piece of infrastructure (and is a privacy-sensitive piece; see below).
- **Human oversight is a regulatory requirement** for high-risk EU AI Act systems (Annex III), and is the standard-of-care defence in US civil-liability contexts for consequential CV decisions.

### Known failure modes of operator-loop systems

- **Alert fatigue** — the operator ignores the UI because too many alerts are false. The staff-altitude practice is to measure alerts-per-hour and tune the threshold to the attention budget.
- **Automation bias** — the operator rubber-stamps the model because they trust it. UX design (require a reason code for "reject", randomise control cases) mitigates.
- **Privacy drift** — the retraining loop accumulates personally identifiable context; what started as "detect shoplifting" becomes "a database of everyone in the store." Data-governance controls (retention limits, de-identification of training samples, access control) must be designed in, not retrofit.
- **Ground-truth asymmetry** — operators confirm positives but rarely explicitly confirm negatives; the retraining set is biased toward positives. Design the UI to capture negatives.

## Known pitfalls specific to this vertical

- **Dataset licensing**. Many legacy datasets (MS-Celeb-1M, DukeMTMC, VGGFace2 for commercial use) have been retracted or restricted. Verify every training dataset's licensing and consent status; use currently-available cleared datasets or your own licensed data.
- **Cross-site generalisation**. A system trained on one retail chain's cameras rarely generalises to another without a per-site fine-tune. Budget for it.
- **Camera / vendor drift**. Camera firmware updates can shift the image statistics enough to degrade a tightly-tuned anomaly detector. Monitor camera-level statistics.
- **Occlusion + viewpoint**. Retail / security scenes have high occlusion; most benchmarks don't; measure on representative-geometry data.
- **Night / low-light**. IR camera imagery is categorically different from daytime visible; a model trained on one does not transfer.
- **Children in the scene**. Any system that processes imagery of children has a heightened regulatory bar (US COPPA, EU GDPR special categories). If the deployment context includes children (retail, public spaces), flag it to the governance peer.

## What the CV engineer does NOT own on this vertical

- **The operator UX + workflow**. The operator's review UI — alert triage, context rendering, decision capture, escalation — is product / operations; the CV engineer supplies the alert payload with the right fields, the precision-recall curve for threshold tuning, and the failure-mode catalogue.
- **The alert threshold choice**. The CV engineer produces the precision-recall curve + the target false-alert rate per operator; the operations team picks the deployment threshold.
- **The retention + privacy policy** for recorded video. That is data-governance / legal.
- **The physical response policy** — what the organisation does after an alert — is security / operations / legal, not CV engineering.
- **The EU AI Act compliance program at the product level** — that is [`ai-governance-analyst`](../../../ai-governance-analyst-learning/) (chapter 07).

## Summary

- Industrial / retail / security CV ships through four primitives: anomaly detection, person re-ID, face recognition, action recognition — bound together by an operator-in-the-loop architecture.
- Anomaly detection ships [PaDiM](https://arxiv.org/abs/2011.08785), [PatchCore](https://arxiv.org/abs/2106.08265), [Reverse Distillation](https://arxiv.org/abs/2201.10703) on MVTec AD / MVTec LOCO / VisA; [Anomalib](https://github.com/openvinotoolkit/anomalib) is the default library; evaluation is image + pixel AUROC + PRO + F1max; deployment uses [mod-109](../mod-109-cv-model-compression-and-edge-deployment/)'s ONNX / TensorRT / OpenVINO stack.
- Person re-ID uses ResNet / OSNet / TransReID-style embedders with triplet + ID + centre loss; Market-1501 / MSMT17 are the benchmarks; [torchreid](https://github.com/KaiyangZhou/deep-person-reid) / [fast-reid](https://github.com/JDAI-CV/fast-reid) are the libraries; failure modes (cross-camera colour, cloth change, occlusion, pose) are predictable and must be reported.
- Face recognition is the regulated primitive: ArcFace / CosFace / AdaFace embedders (InsightFace library) matched by cosine similarity; the shipping floor is the **NIST FRVT reporting discipline** — per-demographic FMR / FNMR / FTE at the operating point, 1:1 vs 1:N separately, intersectional reporting; dataset licensing + consent are often the limiting factor.
- Action recognition uses Kinetics-pretrained SlowFast / VideoMAE / X3D / MViT / TimeSformer / VideoSwin; deploys on cropped per-person tracks over short windows; alert reliability comes from the operator loop, not the model standalone.
- The operator-in-the-loop architecture is the cross-primitive design pattern: detector → task head → alert policy → operator UI → decision + feedback. Threshold tuning is to an operator-attention SLO; feedback is the retraining label source.
- Dataset licensing, EU AI Act touchpoints (chapter 07), US state biometric laws (BIPA, CUBI), privacy-sensitive retention, and the physical-response policy all live adjacent to the model — the CV engineer must know them, but the owners are legal / operations / governance.
- Next chapter: the EU AI Act biometric regime (Article 5, Article 6, Annex III, Annex IV) + the consumption contract with `ai-governance-analyst`.
