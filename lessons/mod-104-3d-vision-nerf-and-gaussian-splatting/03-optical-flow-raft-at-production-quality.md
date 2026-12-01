# Optical Flow at Production Quality — the RAFT Family

## Why this matters

Optical flow — dense per-pixel 2D motion between two frames — is the lowest-latency, highest-density motion signal a CV system can extract without a depth sensor. It sits at the input of a surprising number of production pipelines:

- **Video object tracking + segmentation propagation** (SAM 2's memory, XMem, DeAOT, mod-103 chapter 05).
- **Frame interpolation + stabilisation** (every modern codec, every consumer-phone video pipeline).
- **Novel-view supervision for self-supervised depth / NeRF temporal consistency.**
- **Scene flow and 3D motion estimation** (lift flow + depth + camera ego-motion to per-point 3D velocity).
- **Compression for action recognition / sports analytics** (motion features as a cheaper alternative to a 3D-CNN clip).

For a decade, flow was dominated by hand-engineered methods (Lucas–Kanade, Horn–Schunck, variational methods, DeepFlow). Since 2020, the **RAFT family** has been the production default: recurrent all-pairs transform fields, trained on synthetic + mixed data, generalising to in-the-wild video at >80% endpoint-error reduction versus pre-RAFT networks. This chapter pins the family, the shipping path, and the bake-off that makes the choice.

## Flow as a formal task

Given two images `I_1, I_2 : Ω → ℝ^3`, optical flow is a vector field `f : Ω → ℝ^2` such that:

```
I_1(x, y)  ≈  I_2(x + f_x(x, y),  y + f_y(x, y))
```

Flow is **2D** (image-plane) motion of a point. Not depth. Not 3D scene flow (chapter 04). Not ego-motion. It is also fundamentally ill-posed where the brightness-constancy assumption breaks: at occlusions, lighting changes, specular highlights, and in large textureless regions.

### Metrics the field reports

- **End-point error (EPE)** — mean L2 distance between predicted and ground-truth flow vectors in pixels. The headline Sintel / KITTI number.
- **F1-all (KITTI 2015)** — percentage of pixels with EPE > 3 px **or** > 5% of ground-truth magnitude. Sensitive to large-motion failures.
- **1px / 3px / 5px thresholds** — common for drone / aerial where sub-pixel accuracy matters.
- **Masked EPE** — EPE on valid pixels only, important on KITTI where ground-truth is sparse LiDAR-projected.

Canonical benchmarks: [MPI Sintel](http://sintel.is.tue.mpg.de/), [KITTI 2012 / 2015](https://www.cvlibs.net/datasets/kitti/), [HD1K](http://hci-benchmark.iwr.uni-heidelberg.de/), [Spring](https://spring-benchmark.org/), [Middlebury](https://vision.middlebury.edu/flow/).

## Classical flow — what you should know but not ship

- **Lucas–Kanade (1981)** — sparse, assumes small motion, locally constant flow. `cv2.calcOpticalFlowPyrLK` is the sparse LK tracker every tracking pipeline uses as a last-resort fallback.
- **Horn–Schunck (1981)** — dense, global smoothness prior; the variational-method ancestor.
- **TV-L1, [Farnebäck (2003)](https://link.springer.com/chapter/10.1007/3-540-45103-X_50)**, **DIS** (Kroeger et al., ECCV 2016) — classical dense methods still in OpenCV as CPU / GPU fallbacks (`cv2.optflow.createOptFlow_DualTVL1`, `cv2.FarnebackOpticalFlow`, `cv2.DISOpticalFlow`).

Classical flow is still worth carrying for two scenarios:

1. **Budget-constrained edge** where you cannot ship a 5M-parameter network and sub-pixel accuracy is not required — Farnebäck on CPU is ~50 fps at 640×480.
2. **Initializer for deep flow refinement** or as a tie-breaker in the "is this flow network hallucinating?" debugging.

For every other case: ship RAFT or a RAFT-descendant.

## FlowNet / FlowNet 2 / PWC-Net — the pre-RAFT lineage

- [**FlowNet** (Dosovitskiy et al., ICCV 2015, arXiv:1504.06852)](https://arxiv.org/abs/1504.06852) — first CNN for dense flow; introduced the FlyingChairs synthetic dataset.
- [**FlowNet 2.0** (Ilg et al., CVPR 2017, arXiv:1612.01925)](https://arxiv.org/abs/1612.01925) — stacked refinement; FlyingThings3D.
- [**PWC-Net** (Sun et al., CVPR 2018, arXiv:1709.02371)](https://arxiv.org/abs/1709.02371) — Pyramid, Warping, Cost volume; the first reliably production-trainable flow net.

Pre-RAFT networks are of **historical** interest only in 2024+. Do not ship a new PWC-Net.

## RAFT — the production default

[**RAFT: Recurrent All-Pairs Field Transforms for Optical Flow** (Teed & Deng, ECCV 2020 best paper, [arXiv:2003.12039](https://arxiv.org/abs/2003.12039))](https://arxiv.org/abs/2003.12039) is the paper every modern flow / stereo / scene-flow network descends from.

### The architecture in three ideas

1. **All-pairs 4D correlation volume.** For a feature map at `1/8` resolution, compute `corr[i,j,k,l] = ⟨feat1[i,j], feat2[k,l]⟩` — a 4D tensor of all pairs. Cached once per image pair; indexed by current flow estimate at every refinement step.
2. **Iterative refinement with a ConvGRU.** Starts flow at zero. At each step, index the 4D volume at the current flow, concatenate with context features, update flow with a ConvGRU. 12–32 iterations in training; typically 20 at inference.
3. **Shared recurrent update operator.** One set of GRU weights unrolled across iterations — no scale pyramid, no warping cascade.

### Why RAFT won

- EPE on Sintel (clean) dropped from PWC-Net's ~2.5 to RAFT's ~1.4.
- First-time the same model trained on FlyingThings3D transferred cleanly to KITTI without a KITTI-specific head.
- Simple, auditable architecture — one correlation volume, one GRU.
- Reference code is clean PyTorch: [`princeton-vl/RAFT`](https://github.com/princeton-vl/RAFT).

### RAFT in production

- `torchvision.models.optical_flow.raft_large` / `raft_small` ship pretrained Sintel / Things weights. [`torchvision` docs](https://pytorch.org/vision/stable/models/raft.html).
- MMFlow has a RAFT config with multi-dataset training.
- `kornia.contrib.RAFT` wraps the reference weights.

Operational facts to carry:
- RAFT predicts flow at `1/8` resolution and upsamples with a learned convex combination. Do not naive-bilinear-upsample.
- Default inference uses 20 iterations. Each iteration is cheap; truncating to 10 at inference is a +EPE penalty that is usually acceptable for a 2× speedup.
- Trained on `raft_large` at 400×720; works at larger input but memory scales with `(H·W)²` because of the correlation volume. For 4K input, downsample to 1080p or use GMA / downstream tiling.

## The RAFT descendants — what has superseded vanilla RAFT

### GMA (Global Motion Aggregation)

[**GMA** (Jiang et al., ICCV 2021, [arXiv:2104.02409](https://arxiv.org/abs/2104.02409))](https://arxiv.org/abs/2104.02409) adds a transformer-style aggregation module over RAFT's hidden state. Fixes RAFT's main failure case: **occluded regions get no useful correlation signal**, so flow collapses. GMA aggregates motion from unoccluded areas with similar appearance.

Ship when flow quality on video with heavy occlusion matters (dense scenes, people walking in front of other people). [`zacjiang/GMA`](https://github.com/zacjiang/GMA).

### GMFlow — attention-based flow

[**GMFlow** (Xu et al., CVPR 2022 oral, [arXiv:2111.13680](https://arxiv.org/abs/2111.13680))](https://arxiv.org/abs/2111.13680) formulates flow as global feature matching via transformer cross-attention, no correlation volume, no iterative refinement. Matches RAFT at a fraction of the memory and runtime.

Follow-up [**Unimatch** (Xu et al., TPAMI 2023, [arXiv:2211.05783](https://arxiv.org/abs/2211.05783))](https://arxiv.org/abs/2211.05783) extends GMFlow to stereo and depth under one architecture — the production-friendly point is **"one network for flow + stereo + rectified-pair depth"**, which simplifies the deployment footprint.

[`autonomousvision/unimatch`](https://github.com/autonomousvision/unimatch) is the canonical implementation.

### FlowFormer / FlowFormer++

[**FlowFormer** (Huang et al., ECCV 2022, [arXiv:2203.16194](https://arxiv.org/abs/2203.16194))](https://arxiv.org/abs/2203.16194) and [**FlowFormer++** (Shi et al., CVPR 2023, [arXiv:2303.01237](https://arxiv.org/abs/2303.01237))](https://arxiv.org/abs/2303.01237) encode the 4D cost volume with a transformer; current frontier on Sintel / KITTI. Slower than RAFT; ship only when EPE is contractual.

### SEA-RAFT — the modern default for production

[**SEA-RAFT: Simple, Efficient, Accurate RAFT** (Wang et al., ECCV 2024, [arXiv:2405.14793](https://arxiv.org/abs/2405.14793))](https://arxiv.org/abs/2405.14793) reworks RAFT with:
- Mixed-dataset pretraining recipe.
- A rigid-prior initialization that reduces required iterations.
- A mixture-of-Laplace loss for probabilistic flow with uncertainty.

SEA-RAFT is the **cleanest 2024 drop-in replacement** for vanilla RAFT — same API, better quality, lower latency. Reference: [`princeton-vl/SEA-RAFT`](https://github.com/princeton-vl/SEA-RAFT).

### RAPIDFlow / NeuFlow / mobile-flow

[**NeuFlow v2** (Zhang et al., [arXiv:2408.10161](https://arxiv.org/abs/2408.10161))](https://arxiv.org/abs/2408.10161) targets **real-time edge** — 30 fps on a Jetson Orin with Sintel-close EPE. The option when the latency ceiling is under 50 ms per frame on an edge accelerator.

### Point tracking — adjacent, not flow

Note the adjacent task: **point tracking** ([TAPIR](https://arxiv.org/abs/2306.08637), [CoTracker](https://arxiv.org/abs/2307.07635), [CoTracker3](https://arxiv.org/abs/2410.11831), [Track Anything Rapter (TAPTR)](https://arxiv.org/abs/2403.13042)). These predict long-range per-point tracks through occlusion, not dense pairwise flow. For SAM-2-adjacent video tasks where you need the same points across many frames, point tracking is often the better primitive than per-frame flow.

## The production bake-off — which flow model, when

| Scenario | Default | Why |
|---|---|---|
| Datacenter batch inference, max quality | FlowFormer++ or SEA-RAFT-L | Best EPE on Sintel + KITTI |
| Real-time inference, cloud / A100 | SEA-RAFT or GMFlow | Sub-30 ms per 1080p pair |
| Real-time edge, Jetson Orin / Hexagon | NeuFlow v2 or RAFT-small | 30+ fps on constrained SoCs |
| Video with heavy occlusion / crowds | GMA or SEA-RAFT with its uncertainty head | Occluded-region flow |
| Downstream multi-task (flow + stereo) | Unimatch | Single model for both |
| Long-range point tracks (not dense flow) | CoTracker3 | Different primitive — do not force RAFT |
| CPU-only, fallback, <5 MB model | OpenCV `DISOpticalFlow` or `FarnebackOpticalFlow` | Not deep; still useful |

## Training + fine-tuning — the recipe you will inherit

The standard pretraining regime for a new flow model:

1. **FlyingChairs** (22k pairs of 2D moving chairs) — the warm-up.
2. **FlyingThings3D** — 3D rendered scenes with full ground truth.
3. **MPI Sintel** (clean + final) — cinematic rendered scenes.
4. **KITTI 2015** — sparse LiDAR-projected GT; the "real" transfer.
5. **HD1K** — day-time driving.

Most production releases mix these with a weighted schedule — "Things" is the largest, "KITTI" is weighted up near the end. Reference weight-mix recipe: RAFT's original training schedule in [`princeton-vl/RAFT/train.py`](https://github.com/princeton-vl/RAFT/blob/master/train.py).

For a **domain fine-tune** (your drone footage, your industrial line), self-supervised fine-tuning with brightness / smoothness / edge-aware losses (the Monodepth-style recipe applied to flow, [SelFlow](https://arxiv.org/abs/1904.09117)) often beats labelled fine-tuning because labels are scarce. This is the right production path for a staff-level CV engineer: start from Things+Sintel+KITTI weights, self-supervise on your unlabelled domain.

## Operational pitfalls

- **Sub-pixel saturation.** RAFT and descendants predict flow continuously, but your downstream pipeline may clamp to int pixels for warping. Keep flow float through warp.
- **Boundary artefacts from zero-padding.** Flow nets pad with zero and produce garbage at the boundary. Mask the outer ~4 px when you consume flow.
- **Mixed precision.** FP16 inference for RAFT is a free ~1.4× speedup on A100 / H100; verify on your target with a Sintel-val regression test — some layers drop ~0.05 EPE at FP16 and some domains are sensitive.
- **Large-motion saturation.** If your domain has 100+ px motions (fast ego-motion, high frame-rate halving), the correlation search window may be insufficient. RAFT's default search radius is 4 (so captures motion up to 4·8=32 px per iteration); increasing it costs memory quadratically. GMFlow / Unimatch do not have this limit.
- **Temporal flicker.** Frame-pair flow nets have no memory. Chain into a temporal smoother (median across 3 pairs) or use a multi-frame flow net (ALIKED / CoTracker / BiRAFT) when stability across time is contractual.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Teed & Deng — [RAFT (ECCV 2020)](https://arxiv.org/abs/2003.12039) | The template every modern flow net descends from; read twice | 90 min |
| Xu et al. — [Unimatch (TPAMI 2023)](https://arxiv.org/abs/2211.05783) | One architecture for flow + stereo + depth; why attention-based matching displaces correlation volumes | 60 min |
| Wang et al. — [SEA-RAFT (ECCV 2024)](https://arxiv.org/abs/2405.14793) | The 2024 drop-in replacement for RAFT; uncertainty head | 45 min |
| Jiang et al. — [GMA (ICCV 2021)](https://arxiv.org/abs/2104.02409) | Occluded-region handling via global attention | 30 min |
| Zhang et al. — [NeuFlow v2 (2024)](https://arxiv.org/abs/2408.10161) | Real-time edge flow; what to ship on Jetson | 30 min |
| [MPI Sintel site](http://sintel.is.tue.mpg.de/) + [KITTI flow eval](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php) + [Spring benchmark](https://spring-benchmark.org/) | What the headline numbers actually report | 60 min |
| [`torchvision.models.optical_flow` docs](https://pytorch.org/vision/stable/models/raft.html) | API surface, pretrained weights, conventions | 20 min |

## Summary

- Optical flow is the production motion primitive; RAFT is the family that eats every other.
- Vanilla RAFT is understood and shipped; **SEA-RAFT is the 2024 drop-in upgrade**; Unimatch is the one-model-for-both-flow-and-stereo option; NeuFlow v2 is the edge option.
- Classical flow (Farnebäck, DIS) survives only as a CPU fallback or a debugging reference.
- Benchmark on Sintel (clean + final) + KITTI 2015 + your domain's held-out pairs; report EPE and F1-all.
- Flow is 2D image-plane motion; scene flow and point tracking are related but different primitives — pick the right one for the downstream task.
