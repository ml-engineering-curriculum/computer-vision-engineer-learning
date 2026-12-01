# Point-Cloud Deep Learning — PointNet to Point Transformer V3 and Sparse Voxel Networks

## Why this matters

Point clouds are the native output of LiDAR and the second-stage output of every stereo / MVS / depth pipeline (chapter 04). They are irregular, unordered, highly variable in density, and scale from thousands (RGB-D frame) to millions (LiDAR sweep) to billions (city-scale map) of points. The CV engineer in a 3D-perception role must ship a point-cloud model that is fast enough for the sensor's cadence and accurate enough for the downstream task — segmentation, detection, registration, or feature extraction for a downstream module (classifier, SLAM, control).

Three architecture families have dominated:

1. **Point-based networks** — PointNet / PointNet++ / PointNeXt / Point Transformer V3 — operate directly on `(N × 3)` or `(N × C)` tensors.
2. **Voxel / sparse-voxel networks** — MinkowskiEngine, SpConv, TorchSparse — quantise to a sparse grid and run 3D CNNs.
3. **Hybrid / BEV** — PV-RCNN, RangeNet, BEVFusion — fuse voxel + point + image features; the autonomy-stack default.

This chapter pins what each family optimizes for, names the shipping library per family, and gives the staff-level **LiDAR-vs-RGBD** choice matrix.

## The data — what makes point clouds hard

A point cloud is a set `P = {(x_i, y_i, z_i, f_i)}_{i=1..N}` with:
- **No ordering.** Permutation-invariance is a structural requirement.
- **Irregular density.** LiDAR: dense near, sparse far (quadratic falloff). RGB-D: dense everywhere within a frustum.
- **No connectivity.** Unlike a mesh, no edges or faces.
- **Variable `N`.** A sweep from a 64-beam LiDAR is ~120k points; a 128-beam is ~500k; a dense-fused map is 10M+. Batching across N is not free.
- **Per-point features `f_i`.** LiDAR: intensity, return number, elapsed time. RGB-D: colour. SfM: visibility, colour, descriptor.

Standard point-cloud operations operate at ~100× lower throughput than the equivalent 2D CNN operation per nominal FLOP, because gather / scatter patterns stall GPUs. This is why the choice of library matters more than the choice of model.

### Canonical datasets + metrics

| Dataset | Domain | Metric |
|---|---|---|
| [**ShapeNet**](https://shapenet.org/) | Synthetic CAD objects | Classification accuracy; part segmentation IoU |
| [**ModelNet40**](https://modelnet.cs.princeton.edu/) | Synthetic objects | Classification accuracy |
| [**S3DIS** (Stanford 3D Indoor)](http://buildingparser.stanford.edu/dataset.html) | Indoor rooms, scanned with Matterport | Semantic mIoU |
| [**ScanNet / ScanNet v2 / ScanNet++**](https://www.scan-net.org/) | Indoor RGB-D scans | Semantic mIoU, instance AP |
| [**SemanticKITTI**](http://www.semantic-kitti.org/) | Driving LiDAR | Semantic mIoU per class |
| [**nuScenes**](https://www.nuscenes.org/) | Driving multi-sensor | 3D detection NDS / mAP; panoptic segmentation PQ |
| [**Waymo Open Dataset**](https://waymo.com/open/) | Driving multi-sensor | 3D detection mAP; tracking |
| [**KITTI 3D**](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) | Driving LiDAR + camera | 3D / BEV detection AP |

The LiDAR / autonomy stack reports against SemanticKITTI, nuScenes, Waymo; the indoor / RGB-D stack reports against ScanNet / S3DIS; the synthetic-object stack reports against ShapeNet / ModelNet40. **Never evaluate an indoor model against SemanticKITTI numbers — the distributions differ by orders of magnitude.**

## Point-based networks

### PointNet

[**PointNet** (Qi et al., CVPR 2017, arXiv:1612.00593)](https://arxiv.org/abs/1612.00593) — the foundational point-based architecture. Each point is independently passed through a shared MLP; a symmetric aggregator (max-pool) produces a permutation-invariant global feature. Two heads: classification (global feature → MLP) and segmentation (per-point concat of local + global features → MLP).

Why PointNet still matters even in 2024:
- The **conceptual template** — "shared MLP per point + symmetric aggregator" — appears in every successor.
- A clean baseline for any new point-cloud task: 2–4M parameters, trains in minutes, gives a sanity-check number.
- The only point-based network light enough to run on an embedded CPU for simple tasks (pose estimation on a small point set, ICP initialisation).

Weakness: no local structure. PointNet sees each point in isolation; a chair leg and a table leg look identical.

### PointNet++ — local structure via farthest-point sampling + ball query

[**PointNet++** (Qi et al., NeurIPS 2017, arXiv:1706.02413)](https://arxiv.org/abs/1706.02413) adds hierarchical neighborhood aggregation:

1. **Sampling.** Farthest-Point Sampling (FPS) selects representative points — spread-out seed centers.
2. **Grouping.** Ball query (or k-NN) finds neighbors of each seed within radius `r`.
3. **PointNet on neighborhood.** Each neighborhood → PointNet → aggregated feature at the seed.
4. **Hierarchy.** Repeat with increasing `r` to build multi-scale features.

Still the most-cited point-cloud paper in production because:
- Every downstream point-based net inherits the FPS + ball-query + hierarchical-PointNet skeleton.
- Reference CUDA implementations are mature.
- Shipping-grade libraries wrap it cleanly ([Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch) is the common base).

### PointNeXt — the modern training recipe

[**PointNeXt** (Qian et al., NeurIPS 2022, arXiv:2206.04670)](https://arxiv.org/abs/2206.04670) revisits PointNet++ with a modern training recipe (strong augmentation, residual connections, inverted bottleneck) and **restores PointNet++ to competitive performance** vs. transformer-era models. An under-appreciated result: a lot of "transformer beats PointNet" is really "modern training recipe beats 2017 training recipe."

Default to PointNeXt when you need a **simple, fast, well-performing point-based network** without transformer complexity. [`guochengqian/PointNeXt`](https://github.com/guochengqian/PointNeXt).

### Point Transformer and Point Transformer V3

[**Point Transformer** (Zhao et al., ICCV 2021, arXiv:2012.09164)](https://arxiv.org/abs/2012.09164) replaced PointNet++'s aggregation with vector attention over k-NN neighborhoods. Strong on ScanNet / S3DIS; moderately expensive.

[**Point Transformer V2** (Wu et al., NeurIPS 2022, arXiv:2210.05666)](https://arxiv.org/abs/2210.05666) — grouped vector attention + partition-based pooling; cleaner training.

[**Point Transformer V3** (Wu et al., CVPR 2024, arXiv:2312.10035)](https://arxiv.org/abs/2312.10035) — **the current staff-level default for point-based perception** in 2024. The key insight: **serialize** the points (Z-order / Hilbert curve / random) so that attention + convolution become 1D operations. The result: **30× speedup** + state-of-the-art on ScanNet v2, SemanticKITTI, nuScenes, ScanNet++ segmentation simultaneously.

PTv3 is a watershed because it is the first point-cloud network that is **both** the SOTA on multiple benchmarks **and** fast enough to ship. Reference: [`Pointcept/Pointcept`](https://github.com/Pointcept/Pointcept) (the maintained codebase under which PTv3 ships).

For any new point-cloud perception work in 2024: **start with PTv3 in Pointcept, fall back to PointNeXt if the latency budget demands a smaller model**.

## Sparse voxel / sparse-convolution networks

### The trick

Quantise points to a 3D grid; only store occupied voxels; run 3D convolutions over the sparse structure. 3D convolution semantics are preserved, but the GPU only ever touches non-zero voxels — making **1000×** throughput gains on sparse point clouds routine.

Reference papers:

- [**SubmanifoldSparseConvNet** (Graham et al., CVPR 2018, arXiv:1711.10275)](https://arxiv.org/abs/1711.10275) — the submanifold variant that preserves sparsity through layers. The earliest clean formulation; [`facebookresearch/SparseConvNet`](https://github.com/facebookresearch/SparseConvNet).
- [**Minkowski Engine** (Choy et al., CVPR 2019, arXiv:1904.08755)](https://arxiv.org/abs/1904.08755) — generalized n-D sparse convolution; the first production-friendly open-source library. [`NVIDIA/MinkowskiEngine`](https://github.com/NVIDIA/MinkowskiEngine).
- [**spconv** (Yan et al., 2018+)](https://github.com/traveller59/spconv) — the implementation that ships in most autonomy stacks (used by VoxelNet, SECOND, PV-RCNN, CenterPoint).
- [**TorchSparse / TorchSparse++** (MIT HAN Lab)](https://github.com/mit-han-lab/torchsparse) — the modern, benchmark-leading option; [Tang et al., MICRO 2023](https://arxiv.org/abs/2310.17596).

### Sparse voxel architectures

- **MinkUNet** — 3D UNet on sparse voxels; the reference semantic segmentation baseline on SemanticKITTI, nuScenes, ScanNet. Still competitive with PTv3 on many tasks and faster to train.
- **Cylinder3D** ([Zhu et al., CVPR 2021, arXiv:2011.10033](https://arxiv.org/abs/2011.10033)) — cylindrical (not Cartesian) voxelisation for LiDAR; better preserves far-field density.
- **SPVNAS, SPVCNN** ([Tang et al., ECCV 2020, arXiv:2007.16100](https://arxiv.org/abs/2007.16100)) — sparse-voxel + point hybrid.

### Pick between point-based and voxel-based

| Axis | Point-based (PTv3, PointNeXt) | Voxel-based (MinkUNet, Cylinder3D) |
|---|---|---|
| Dense RGB-D | ✅ Strong | Moderate |
| Sparse far-field LiDAR | Moderate | ✅ Strong |
| Memory footprint | Scales with point count | Scales with occupied voxels |
| Rotation / translation inductive bias | Weak (data augmentation only) | Strong (shift-equivariant 3D conv) |
| Fine-grained geometry | ✅ No quantisation error | Loses sub-voxel detail |
| Export to edge | Harder (irregular compute) | Easier (voxel-regular compute) |

Modern hybrids ship both:
- PTv3 is designed to interoperate with sparse-voxel layers via serialisation.
- Autonomy pipelines (PV-RCNN, CenterPoint, [BEVFusion](https://arxiv.org/abs/2205.13542)) use voxel backbones + per-point refinement heads.

## Autonomy-stack 3D detection — a brief tour

3D object detection (chapter 10 of the broader track also touches this; mod-110 goes deep) rides on top of this point-cloud stack:

- **VoxelNet / SECOND** ([Yan et al., Sensors 2018, arXiv:1811.12247](https://arxiv.org/abs/1811.12247)) — voxel + 2D CNN BEV backbone + anchor-based detection head.
- **PointPillars** ([Lang et al., CVPR 2019, arXiv:1812.05784](https://arxiv.org/abs/1812.05784)) — pillar encoding (vertical column voxelisation); fast enough for real-time autonomy; still the production baseline on many autonomy stacks.
- **PV-RCNN** ([Shi et al., CVPR 2020, arXiv:1912.13192](https://arxiv.org/abs/1912.13192)) — point + voxel hybrid.
- **CenterPoint** ([Yin et al., CVPR 2021, arXiv:2006.11275](https://arxiv.org/abs/2006.11275)) — center-based anchor-free detection on BEV features; the current reference baseline on Waymo / nuScenes.
- **BEVFusion** ([Liu et al., ICRA 2023, arXiv:2205.13542](https://arxiv.org/abs/2205.13542)) — camera + LiDAR fusion in BEV space.
- **MVP / TransFusion / FUTR3D** — transformer-based BEV detection.

Reference codebases: [**MMDetection3D**](https://github.com/open-mmlab/mmdetection3d) and [**OpenPCDet**](https://github.com/open-mmlab/OpenPCDet) are the two shipping frameworks (the voxel side of mod-103's framework matrix).

## LiDAR vs. RGB-D — the staff-level choice matrix

| Scenario | Default point-cloud stack | Why |
|---|---|---|
| Automotive LiDAR, panoptic segmentation | PTv3 or Cylinder3D on OpenPCDet / Pointcept | Sparse far-field + many classes |
| Automotive LiDAR, 3D detection | CenterPoint (voxel) in OpenPCDet; BEVFusion if camera fusion needed | The production baselines |
| Indoor ScanNet / S3DIS semantic | PTv3 or MinkUNet in Pointcept / mmdet3d | Both competitive; PTv3 wins on recent leaderboards |
| Indoor RGB-D object detection | MinkUNet backbone + VoteNet / 3DETR head | Dense, small range |
| 3D shape classification (ShapeNet / CAD) | PointNeXt or PCT | Small `N`, synthetic clean data |
| Industrial / inspection high-density point cloud | MinkUNet or TorchSparse with large-receptive-field UNet | Dense, million-point inputs |
| On-robot real-time, Jetson-class edge | MinkUNet-small / PointPillars (detection) | Voxel backbones export more cleanly to TensorRT |
| Research / rapid prototyping | PTv3 in Pointcept | Fewer moving parts; SOTA on most benchmarks |

## The shipping-library decision

Pick **one** point-cloud library per project — do not mix three.

| Library | Scope | Pick when |
|---|---|---|
| [**MinkowskiEngine**](https://github.com/NVIDIA/MinkowskiEngine) (NVIDIA / Choy) | Sparse n-D conv | Research-first, well-documented, stable API |
| [**spconv**](https://github.com/traveller59/spconv) | Sparse 3D conv | OpenPCDet / autonomy stacks ship against this |
| [**TorchSparse / TorchSparse++**](https://github.com/mit-han-lab/torchsparse) | Sparse 3D conv, optimised kernels | Latest performance; MIT HAN Lab reference |
| [**Pointcept**](https://github.com/Pointcept/Pointcept) | PTv3, PointNeXt, MinkUNet, OA-CNN, OctFormer | Modern, maintained, unified; staff-level default in 2024 |
| [**MMDetection3D / MMEngine**](https://github.com/open-mmlab/mmdetection3d) | Autonomy 3D detection + segmentation | Framework-level consistency with mmdet / mmseg |
| [**OpenPCDet**](https://github.com/open-mmlab/OpenPCDet) | Autonomy 3D detection | PointPillars, SECOND, CenterPoint, PV-RCNN ship here |
| [**PyTorch3D**](https://github.com/facebookresearch/pytorch3d) | Differentiable rendering + ops on meshes + point clouds | Mesh-first workflows, differentiable rendering |
| [**Open3D**](http://www.open3d.org/) | Classical ops: ICP, downsampling, visualisation | Pre-ML pipeline; registration; visualisation |
| [**PCL** (Point Cloud Library)](https://pointclouds.org/) | C++ reference classical ops | Robotics C++ codebases, not new deep-learning work |

A good default stack in 2024:

- **Training / research** — Pointcept + PTv3 + MinkowskiEngine or TorchSparse++.
- **Autonomy detection** — OpenPCDet + spconv + CenterPoint / BEVFusion.
- **Classical ops + visualisation** — Open3D.
- **Robotics C++ interop** — PCL for what Open3D doesn't cover.

## Operational pitfalls

- **Voxel size is a hyperparameter you tune per sensor.** Too small → sparse, slow, no local context; too large → quantisation destroys thin structures. Report it alongside mIoU in any experiment; downstream readers will ask.
- **Normalise `(x, y, z)` to a canonical range before the network.** Networks trained on `[−1, 1]`-normalised ShapeNet collapse on raw-metres LiDAR input.
- **Augmentation.** Random SO(3) rotation, mirroring, scaling, Gaussian jitter, random per-point drop. The autonomy-specific augmentations ([`mix3d`](https://arxiv.org/abs/2110.02210), [polarmix](https://arxiv.org/abs/2208.00223), [laserMix](https://arxiv.org/abs/2207.00026)) are the LiDAR equivalent of the Albumentations / Kornia augmentation stack.
- **Class imbalance in LiDAR.** Ground / road points dominate; pedestrians / bicycles are rare. Use lovász-softmax loss, focal loss, or class-weighted sampling.
- **Sync across sensors.** Camera–LiDAR fusion requires sub-ms time alignment and precise extrinsics; stale calibration is the #1 autonomy perception bug.
- **Rolling LiDAR scans.** A 64-beam Velodyne rotating at 10 Hz is not an instantaneous snapshot — points at the start and end of the scan differ by 100 ms of ego-motion. Motion-compensate before training (every autonomy stack does this; make sure your pipeline is).

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Qi et al. — [PointNet (CVPR 2017)](https://arxiv.org/abs/1612.00593) + [PointNet++ (NeurIPS 2017)](https://arxiv.org/abs/1706.02413) | The two founding papers; carry the architecture on reflex | 2 h |
| Qian et al. — [PointNeXt (NeurIPS 2022)](https://arxiv.org/abs/2206.04670) | PointNet++ brought up to date; the "training recipe matters" result | 60 min |
| Wu et al. — [Point Transformer V3 (CVPR 2024)](https://arxiv.org/abs/2312.10035) | The current staff-level default | 90 min |
| Choy et al. — [MinkowskiEngine (CVPR 2019)](https://arxiv.org/abs/1904.08755) | The sparse-convolution reference; still shipping | 60 min |
| Graham et al. — [SparseConvNet (CVPR 2018)](https://arxiv.org/abs/1711.10275) | The submanifold-sparsity trick | 45 min |
| Lang et al. — [PointPillars (CVPR 2019)](https://arxiv.org/abs/1812.05784) + Yin et al. — [CenterPoint (CVPR 2021)](https://arxiv.org/abs/2006.11275) | Autonomy 3D detection baselines | 90 min |
| Liu et al. — [BEVFusion (ICRA 2023)](https://arxiv.org/abs/2205.13542) | Camera–LiDAR fusion in BEV | 60 min |
| Tang et al. — [TorchSparse++ (MICRO 2023)](https://arxiv.org/abs/2310.17596) | The current optimised sparse-conv backend | 45 min |

## Summary

- Point-cloud deep learning has three dominant families: point-based (PointNet → PTv3), voxel/sparse-conv (SparseConvNet → MinkowskiEngine → TorchSparse), and hybrid / BEV (PointPillars → CenterPoint → BEVFusion).
- The 2024 staff-level defaults: **PTv3 in Pointcept** for segmentation research + production; **MinkUNet** for indoor RGB-D and small-model edge; **CenterPoint / BEVFusion in OpenPCDet** for autonomy 3D detection.
- Point-based nets do fine-grained geometry; voxel nets do large-scale sparse LiDAR; pick per sensor.
- Pick **one** shipping library per project; the fragmentation is where staff-level bugs hide.
- LiDAR vs. RGB-D: different point-density regimes, different augmentations, different metric floors — do not share a config across them.
