# exercise-04: Mask2Former Panoptic Segmentation Production Recipe

**Estimated effort:** 4 hours.

## Objective

Produce a reproducible "Mask2Former in production" recipe: fine-tune a Mask2Former on a domain-specific panoptic dataset, evaluate with Panoptic Quality (PQ) and its decompositions, and ship a short production readiness report that names what would need to be true before this model is launched. The point is to experience the Mask2Former codebase at engineer depth and to practice the *panoptic* evaluation protocol — not just mIoU or mask AP, but PQ with the thing / stuff decomposition.

## Prerequisites

- Chapter 03 (segmentation in production) — especially the Mask2Former and PQ-metric sections.
- Chapter 07 (shipping frameworks) — Detectron2 and the `Mask2Former` project.
- Chapter 08 (evaluation) — PQ, SQ, RQ definitions.
- PyTorch environment with CUDA and ≥ 24 GB VRAM (Mask2Former is memory-heavy; use gradient accumulation if constrained).
- [`facebookresearch/Mask2Former`](https://github.com/facebookresearch/Mask2Former) installed from source (depends on Detectron2 + MultiScaleDeformableAttention custom op).
- Alternative — Hugging Face Transformers `Mask2FormerForUniversalSegmentation` ([docs](https://huggingface.co/docs/transformers/model_doc/mask2former)) if you want the easier integration path.
- A panoptic dataset — pick one:
    - [COCO 2017 panoptic](https://cocodataset.org/#panoptic-2020) — standard reference.
    - [Cityscapes panoptic](https://www.cityscapes-dataset.com/) — urban driving flavour.
    - [ADE20K panoptic](https://github.com/CSAILVision/ADE20K) — scene parsing.
    - An in-domain dataset you convert to COCO-panoptic format via [`panopticapi`](https://github.com/cocodataset/panopticapi).

## Problem statement

Fine-tune Mask2Former on a panoptic dataset. You have two shipping paths — pick one and justify.

- **Path A — fine-tune from a COCO-panoptic-pretrained checkpoint.** Start from `facebook/mask2former-swin-base-coco-panoptic` or the Detectron2 `Mask2Former/configs/coco/panoptic-segmentation/swin/maskformer2_swin_base_IN21k_384_bs16_50ep.yaml` checkpoint. Reduce epochs; the pretrained checkpoint already carries most of the heavy lifting.
- **Path B — train from an ImageNet-pretrained Swin or ConvNeXt backbone.** Cold-start panoptic training; ~50 epochs minimum. Choose this only if your domain is far from COCO and the domain-shift would destroy the panoptic-head weights anyway.

Document which path you chose and why.

## Requirements

1. **Dataset conversion + sanity check.** Convert the dataset to COCO-panoptic format if not already. Use `panopticapi.utils.rgb2id` to sanity-check that your panoptic PNGs round-trip to and from `segments_info`. Confirm that stuff categories are marked `isthing: 0` and thing categories `isthing: 1`.
2. **Baseline + fine-tune.** Record the pretrained-checkpoint PQ on your val set *before* fine-tuning (to establish the baseline). Then fine-tune for a short budget (10-30 epochs if starting from a pretrained panoptic checkpoint).
3. **Evaluation with the official panoptic metric.** Run the [`panopticapi`](https://github.com/cocodataset/panopticapi) evaluator to compute `PQ / SQ / RQ` plus the `PQ_thing / PQ_stuff / RQ_thing / RQ_stuff / SQ_thing / SQ_stuff` splits. Do not shortcut with mIoU.
4. **Mask-quality inspection.** For 20 random val images, overlay the predicted panoptic segmentation and the ground truth. Produce a small gallery (markdown or HTML).
5. **Latency + memory measurement.** Record forward pass latency on your target precision (FP16 or BF16) for the chosen backbone at batch 1 on one GPU. Record peak VRAM. These are the numbers the production team will want.
6. **Production readiness report (one Markdown page)** including:
    - Dataset + path choice (A or B) + why.
    - Baseline PQ before fine-tune, final PQ after fine-tune, delta, and the thing/stuff decomposition.
    - A per-class breakdown — identify the worst three classes by `PQ_c`, with a one-sentence hypothesis per class.
    - Latency + memory numbers at target precision.
    - A "would I ship this" verdict naming the surface (datacenter GPU recommended), the precision (FP16 or BF16 default; INT8 is immature for Mask2Former), and the outstanding work.
    - A boundary memo: one sentence each on (a) what mod-109 would need to compress this for edge deployment; (b) what mod-106 (generative conditioning) would do with these masks; (c) what mod-108 (robustness eval) would add.

## Starter guidance

- **The MultiScaleDeformableAttention custom op is the install trap.** Build it from source (`cd Mask2Former/mask2former/modeling/pixel_decoder/ops && sh make.sh`) and verify with the smoke test before any training.
- **Panoptic is train-expensive.** Mask2Former with Swin-Base on COCO panoptic takes ~24-48 h on 8 A100s for a full run. Short-budget fine-tunes from a pretrained checkpoint are the exercise target.
- **PQ sensitivity to IoU=0.5.** The panoptic metric requires IoU ≥ 0.5 to count a TP segment. A model that produces slightly-undersized masks can have high mIoU and low PQ — mind the gap.
- **Thing vs stuff decomposition is the staff-level signal.** `PQ_thing < PQ_stuff` means the model is good at semantic regions but confused on instances. The opposite failure mode exists too; chapter 03 names it.
- **Hugging Face `Mask2FormerForUniversalSegmentation`** is easier to fine-tune but harder to export cleanly. The Detectron2 reference code is the opposite trade-off. The report should name the trade-off.
- **Don't confuse PQ with mAP.** Reviewers will ask; publish both if the dataset has both evaluation protocols (COCO panoptic val has both the panoptic metric and the detection metric).

## Acceptance criteria

The recipe is complete when:

- The fine-tune ran end-to-end from the pinned starting checkpoint + dataset + Mask2Former + Detectron2 versions. The config and the exact commands are in the repo.
- `panopticapi.evaluation.pq_compute` ran on the val split; the final PQ report is in the repo as JSON and in the Markdown report.
- Per-class and thing/stuff decompositions are present. The three worst classes are named with hypotheses.
- Latency + memory numbers are in the report, labeled with precision and hardware.
- The production-readiness verdict is specific — surface, precision, outstanding work, boundary pointers to mod-106 / 108 / 109.
- A peer can reproduce the fine-tune and the eval end-to-end from `./reproduce.sh` or an equivalent documented script.

## Stretch goals

- **Compare against OneFormer** ([`SHI-Labs/OneFormer`](https://github.com/SHI-Labs/OneFormer)) on the same dataset — one trained model, three tasks (semantic / instance / panoptic) via a task token. The comparison reveals when the "one model for all three" ergonomic wins.
- **Train with a different backbone.** Swap Swin-Base for ConvNeXt-Base or DINOv2 ViT-Base (via `detrex`); compare PQ at matched compute. The backbone-choice chapter from mod-102 is now concrete.
- **Export to ONNX.** Attempt `torch.onnx.export` on your fine-tuned Mask2Former. Most teams hit the MultiScaleDeformableAttention op as a blocker; document the failure and the workaround (rewrite the op with native PyTorch, or export without it).
- **Add BoundaryIoU.** Implement [`arXiv:2103.16562`](https://arxiv.org/abs/2103.16562) and report BoundaryIoU alongside PQ. Products that consume masks as ControlNet conditioning (mod-106) care about the mask edge, not the mask area.
- **Measure under distribution shift.** Evaluate the fine-tuned model on an out-of-distribution val slice (a different city for Cityscapes, a different time-of-day for an in-domain dataset). Previews mod-108.
