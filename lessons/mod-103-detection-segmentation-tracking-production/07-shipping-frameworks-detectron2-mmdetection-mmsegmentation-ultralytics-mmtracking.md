# Shipping Frameworks — Detectron2, MMDetection, MMSegmentation, Ultralytics, MMTracking

## Why this matters

Papers are reproduced in dozens of forks; production is shipped from five or six codebases. A staff-altitude CV engineer picks the shipping framework *per team* based on what the framework optimises for — accuracy iteration, speed to deploy, model zoo breadth, licence, or export maturity — and defends the pick.

This chapter names the five shipping frameworks you will actually encounter in production, what each is good at, where each breaks, and how to combine them in one organisation without creating a maintenance mess.

## The five frameworks on one page

| Framework | Primary scope | Primary strength | Primary weakness | Licence | Shipped where |
|---|---|---|---|---|---|
| [Detectron2](https://github.com/facebookresearch/detectron2) | Detection + instance seg + panoptic + dense tasks | Reference implementations from Meta FAIR research; Mask2Former / DensePose / ViTDet | Smaller model zoo than MMDet; slower pace of new-paper support | Apache-2.0 | Meta / FAIR papers; many academic + industrial labs |
| [MMDetection](https://github.com/open-mmlab/mmdetection) | Detection + instance seg (40+ families) | Largest detection model zoo in open source | Steep config-system learning curve; MMEngine API has changed | Apache-2.0 | Chinese research labs; many Asian production shops |
| [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | Semantic + panoptic segmentation (via Mask2Former configs) | Largest semantic-seg model zoo | Same config-system friction as MMDet | Apache-2.0 | Default semantic-seg for most research |
| [Ultralytics](https://github.com/ultralytics/ultralytics) | YOLOv8 / v10 / v11 + RT-DETR + SAM/SAM 2 + classification + pose | Best export path; one-liner CLI; built-in tracking | AGPL-3.0; only the YOLO-family models are first-class | AGPL-3.0 | Nearly every edge / mobile YOLO production path |
| [MMTracking](https://github.com/open-mmlab/mmtracking) | MOT + SOT + VIS + VOS | Broadest tracker zoo in open source | OpenMMLab core maintenance slowed; MMTracking merged into the broader MMLab track tooling | Apache-2.0 | MOT research + many surveillance + sports products |
| (also [Hugging Face Transformers](https://huggingface.co/docs/transformers/)) | Model-zoo via `pipeline` / `AutoModel` for detection + segmentation | Easiest cross-task inference API | Not a training framework; smaller zoo for CV than NLP | Apache-2.0 | Quick prototyping + inference serving |

## Framework-by-framework depth

### Detectron2

[Detectron2](https://github.com/facebookresearch/detectron2) is Meta FAIR's reference codebase. The core is small, the abstractions are deep, and every Meta-published detection / instance-seg paper has a Detectron2 fork.

What ships:

- **Detection:** Faster R-CNN, Cascade R-CNN, RetinaNet, FCOS, Mask R-CNN, Panoptic FPN, PointRend, DensePose, ViTDet.
- **Segmentation:** Mask R-CNN + variants; [Mask2Former lives as a project](https://github.com/facebookresearch/Mask2Former) rather than inside Detectron2 itself.
- **Config:** YAML (`LazyConfig`-based Python configs are the newer path and more composable).
- **Export:** TorchScript, ONNX via `detectron2.export`; TensorRT via NVIDIA's [TRT samples](https://github.com/NVIDIA/TensorRT/tree/main/samples) — not as polished as Ultralytics.

Ship Detectron2 when:

- The task is Mask R-CNN / Cascade Mask R-CNN / Mask2Former-based instance / panoptic segmentation.
- The team is already reading Meta FAIR papers and wants the reference implementations.
- The workflow is "write a project in the `projects/` convention" — a research-shaped flow.

Avoid Detectron2 when the task is real-time YOLO-style detection — Ultralytics is simpler and faster.

### MMDetection

[MMDetection](https://github.com/open-mmlab/mmdetection) is OpenMMLab's detection codebase and the largest-model-zoo detection framework in open source. ~500 configs covering RetinaNet, Faster R-CNN, Cascade R-CNN, FCOS, YOLOv3-v8, DETR, Deformable DETR, DINO, RTMDet, CenterNet, GLIP, Grounding DINO, and more.

What ships:

- **Detection:** everything above.
- **Instance seg:** Mask R-CNN, Cascade Mask R-CNN, QueryInst, Mask2Former, SOLOv2.
- **Config:** Python-based, highly inheritable (`_base_` chains). This is the MMDet learning curve.
- **Export:** via [MMDeploy](https://github.com/open-mmlab/mmdeploy); supports ONNX / TensorRT / ncnn / OpenVINO / Core ML. Less first-class than Ultralytics' export pipeline but broad.

Ship MMDetection when:

- The task needs a model not in Detectron2 (DETR family, Grounding DINO, RTMDet, QueryInst).
- The team can absorb the config-inheritance cost — in return you get the largest zoo in open source.
- You need Open-Vocabulary GLIP / Grounding DINO + a classical detector in one framework.

Avoid when:

- The team is small and the task is YOLO / real-time — Ultralytics is one hour of ramp, not one week.
- You need the Hugging Face Hub ergonomics — MMDetection weights are pinned per-config via URLs that occasionally rot; pin to a specific release tag in the registry.

### MMSegmentation

[MMSegmentation](https://github.com/open-mmlab/mmsegmentation) is OpenMMLab's semantic-segmentation codebase, built on the same MMEngine foundations as MMDet. It is the broadest semantic-seg zoo in open source.

What ships:

- **Semantic segmentation:** FCN, PSPNet, DeepLabV3+, UperNet, Segmenter, SegFormer, SegNeXt, Mask2Former (panoptic-capable), SAN, SETR, and more.
- **Backbones:** every modern vision backbone (Swin, ConvNeXt, HRNet, BEiT, ViT, MixTransformer).
- **Export:** via MMDeploy.

Default to MMSegmentation for semantic + panoptic segmentation tasks when the deployment surface is datacenter GPU and the team accepts the MMEngine config system. For real-time semantic seg on edge, SegFormer via Hugging Face Transformers + a direct ONNX export is often less work.

### Ultralytics

[Ultralytics](https://github.com/ultralytics/ultralytics) is the shipping path for YOLO. It also ships RT-DETR, SAM, MobileSAM, and FastSAM wrappers, classification, pose, and oriented bounding boxes.

What makes it the production default for edge detection:

- **One-line CLI.** `yolo detect train data=... model=yolo11m.pt` and `yolo export model=... format=engine`. Non-ML engineers can ship a baseline.
- **The export pipeline covers every edge surface.** ONNX, TensorRT engine (`.engine`), OpenVINO, CoreML (`.mlpackage`), LiteRT (`.tflite`), PaddlePaddle, NCNN, MNN, IMX, Rockchip, etc.
- **Tracking baked in.** `model.track(source=..., tracker="bytetrack.yaml")` produces tracked output; no extra install.
- **Hugging Face Hub integration.** Weights push / pull from the Hub.

Known gotchas:

- **AGPL-3.0 licence.** Shipping proprietary code that links against Ultralytics code or weights is a legal signoff. [Ultralytics sells a commercial licence](https://ultralytics.com/license) for this exact reason. Ship-time decision; name it at review.
- **Model scope is YOLO-family-centric.** Ultralytics will add the models it wants to add. Do not depend on Ultralytics for arbitrary detectors — if the team needs a non-YOLO model, Detectron2 or MMDetection is the better framework.

Ship Ultralytics when:

- Real-time detection on edge / mobile / cloud is the primary task.
- Export maturity is the gating concern.
- The team is small and velocity matters.
- The licence has been cleared (or AGPL is acceptable).

### MMTracking (and the OpenMMLab tracking landscape)

[MMTracking](https://github.com/open-mmlab/mmtracking) is OpenMMLab's tracking codebase: MOT, SOT (single-object tracking), VIS (video instance segmentation), VOS (video object segmentation).

What ships:

- **MOT:** SORT, DeepSORT, ByteTrack, OC-SORT, StrongSORT, QDTrack, Tracktor, FairMOT.
- **SOT:** SiamRPN++, PrDiMP, MixFormer.
- **VIS:** MaskTrack R-CNN, SeqFormer.
- **VOS:** STM, AOT.

MMTracking is the reference MOT codebase because it ships every SORT-family tracker and most research-grade trackers under one API. Current maintenance activity on the repo has slowed — verify at the time you adopt. For simple production MOT, the Ultralytics built-in tracker is often sufficient; for research-grade MOT (benchmarking against MOTChallenge, DanceTrack, BDD100K), MMTracking is still the best starting point.

### Hugging Face Transformers (honourable mention)

Not a training framework, but increasingly the **inference serving** path:

- `pipeline("object-detection", model="facebook/detr-resnet-50")` is one line.
- OWL-ViT, OWLv2, Grounding DINO, SAM, SAM 2, Mask2Former, SegFormer, OneFormer, ConditionalDETR, and Deformable DETR all ship via `AutoModel`.
- [Optimum](https://huggingface.co/docs/optimum/) handles ONNX export and quantization for a subset.

Use Hugging Face when:

- You need inference-only on a model you did not train.
- You want a single API across many model families for a serving stack.
- You are building a VLM pipeline (mod-105) and reach for the detection model from the same library.

Do not use Hugging Face Transformers as the *training* framework for a shipping detector — the fine-tune ergonomics are weaker than MMDet / Detectron2 / Ultralytics, and the model zoo for detection / segmentation is smaller than MMDet's.

## The two-framework rule

An organisation shipping multiple CV products should land on **two shipping frameworks**, not five. The pattern that works:

- **One real-time framework** (Ultralytics or a vendored YOLO fork) for edge / mobile products.
- **One accuracy-first framework** (Detectron2 or MMDetection) for cloud / datacenter products that prioritise accuracy and research throughput.

Most organisations end up with:

- Ultralytics + Detectron2, or
- Ultralytics + MMDetection (+ MMSegmentation), or
- Ultralytics + Hugging Face Transformers (for VLM-heavy stacks).

The two-framework rule is pragmatic: more than two frameworks means divergent training infra, divergent export tooling, divergent test harnesses, and divergent CI. Pay the cost of narrowing early.

## Config-system pitfalls

Each framework has a config system. A staff-level failure mode is adopting a framework's config without understanding where the state lives.

- **Detectron2:** YAML or LazyConfig Python. LazyConfig is the recommended modern path (composable, type-checked). Read the [LazyConfig docs](https://detectron2.readthedocs.io/en/latest/tutorials/lazyconfigs.html) before writing your first config.
- **MMEngine (MMDetection / MMSegmentation / MMTracking):** Python configs with `_base_` inheritance chains. The chain can be 4-5 deep. When a config inherits from another that inherits from another, the override semantics are not trivial. Use `python tools/misc/print_config.py <config>` to flatten before editing.
- **Ultralytics:** YAML (dataset + hyperparameters) + Python API. The YAML is simple, but the Python API has non-obvious defaults; always `print(model.model.args)` before training.
- **Hugging Face Transformers:** no config file; config is in the `AutoConfig` kwargs. Trainer / TrainingArguments owns the training-loop knobs.

The failure mode you want to avoid: a team reports accuracy drop on a re-train; six hours of debugging reveal that a buried config change in a parent `_base_` config altered the augmentation pipeline. This is a real-world MMDet failure mode — flatten and lock the config early in a project.

## Model-zoo pinning and registry hygiene

Every framework lists pretrained weights by URL. URLs rot. Pin by SHA — not by URL — at the registry layer. mod-102 chapter 06 set this standard; chapter 07 restates it for detection / segmentation / tracking:

- Pin the **model code** to a tag or commit sha of the framework.
- Pin the **weights** to a sha256 of the download.
- Pin the **training-dataset version** to a DVC / Delta / internal-registry version.
- Pin the **inference preprocessing** to the framework's version-specific transform object, not to a reimplementation.

A re-training that is not byte-reproducible should be a review flag.

## Export + deployment matrix

| Framework | ONNX | TensorRT | OpenVINO | CoreML | LiteRT | NCNN | WebGPU |
|---|---|---|---|---|---|---|---|
| Ultralytics | first-class | first-class | first-class | first-class | first-class | first-class | via ONNX Runtime Web |
| Detectron2 | OK (via caffe2_tracing or ONNX) | via TRT samples | third-party | third-party | third-party | third-party | third-party |
| MMDetection | via [MMDeploy](https://github.com/open-mmlab/mmdeploy) | via MMDeploy | via MMDeploy | third-party | via MMDeploy | via MMDeploy | third-party |
| MMSegmentation | via MMDeploy | via MMDeploy | via MMDeploy | third-party | via MMDeploy | via MMDeploy | third-party |
| HF Transformers | via [Optimum](https://huggingface.co/docs/optimum/) | via Optimum / TRT-LLM | via Optimum | third-party | third-party | third-party | via ONNX Runtime Web |

"First-class" means the export command ships inside the framework and is tested against the model zoo on every release. "Via" means the export exists but you will hit less-trodden paths.

If the deployment surface is non-GPU (mobile, embedded, browser), Ultralytics' export maturity is a large factor in the framework pick.

## Boundaries to other modules

- **Compression + export depth** → [`mod-109`](../mod-109-cv-model-compression-and-edge-deployment). Int8 QAT, structured pruning, distillation across these frameworks lives there.
- **Training-platform details** → routes to `training-pipeline-engineer` (peer, L25). Framework-agnostic distributed training is their domain.
- **Kernel / fused-op depth** → routes to `ai-infra-performance` (peer, L30). Custom CUDA ops that detector codebases depend on live there.
- **Data engineering** → [`mod-107`](../mod-107-cv-data-engineering-and-synthetic-data). Each framework assumes a specific dataset format (COCO JSON, YOLO txt, MMEngine custom datasets); data pipeline owns the conversion contract.
- **Evaluation** → [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety). Framework-reported metrics (COCO AP, mIoU, MOTA/HOTA) are proxies; domain-specific evals live in mod-108.

## Summary

- Five frameworks dominate production CV: Detectron2, MMDetection, MMSegmentation, Ultralytics, MMTracking (+ Hugging Face Transformers for inference).
- Default two-framework split: Ultralytics (real-time) + Detectron2 or MMDetection (accuracy-first).
- Ultralytics has the best export story; MMDet has the largest detection zoo; Detectron2 has the cleanest research-shaped API; MMTracking has the broadest MOT coverage.
- Ultralytics is AGPL-3.0; name the licence at review time.
- Flatten and lock configs early; pin model + weights by SHA; keep the data-pipeline contract in mod-107 and the export contract in mod-109.
