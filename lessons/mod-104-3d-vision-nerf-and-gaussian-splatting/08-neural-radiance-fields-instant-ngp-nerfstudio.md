# Neural Radiance Fields — Instant-NGP and nerfstudio

## Why this matters

Neural Radiance Fields (NeRF) changed the economics of 3D scene reconstruction overnight in 2020. Instead of meshes or point clouds, the scene is a continuous volumetric function `(x, y, z, θ, φ) → (c, σ)` learned from posed images — differentiably, end-to-end, with photorealistic novel-view synthesis as the default output. Within four years, the technology has moved from a 2-day training run on a V100 to minutes on a single 3090 (Instant-NGP, 2022) and into a maintained production harness (nerfstudio, 2022+).

A staff-altitude CV engineer in a 3D-reconstruction, VFX, digital-twin, simulation-data, or robotics-asset role must ship NeRF — know its production variants, defend its tradeoffs against 3D Gaussian Splatting (chapter 09), and own the perception-contract handoff (chapter 10).

## The task NeRF solves

Given `N` posed images `{(I_i, P_i)}_{i=1..N}` of a static scene, produce a function `F_θ : (x, y, z, d) → (c, σ)` mapping position + view direction to colour + volume density, such that **volume-rendering** `F_θ` along any camera ray produces an image consistent with the training views — and, critically, with any **novel** view not in the training set.

### The volume-rendering integral

For a camera ray `r(t) = o + t·d`, pixel colour is:

```
C(r) = ∫_{t_near}^{t_far}  T(t) · σ(r(t)) · c(r(t), d)  dt,

      where  T(t) = exp( − ∫_{t_near}^{t} σ(r(s)) ds )
```

Numerically approximated by stratified sampling along the ray:

```
C(r) ≈ Σ_i  T_i · (1 − exp(−σ_i · δ_i)) · c_i,

      T_i = exp(− Σ_{j<i} σ_j · δ_j)
```

This is the **differentiable volume renderer** every modern NeRF implementation uses. It is also the compute bottleneck — every pixel needs 64–256 MLP evaluations per ray.

## Vanilla NeRF — the paper to read once

[**NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis** (Mildenhall et al., ECCV 2020 best paper, [arXiv:2003.08934](https://arxiv.org/abs/2003.08934))](https://arxiv.org/abs/2003.08934). The paper every staff-level engineer in this space has read.

Core ideas:
1. **Scene = MLP** mapping `(x, y, z, d) → (c, σ)`. Early layers predict density + feature from position; later layers add view direction + predict colour.
2. **Positional encoding** — raw `(x, y, z)` is embedded via `γ(p) = [sin(2^k π p), cos(2^k π p)]_{k=0..L-1}`. Without this, the MLP cannot represent high-frequency detail (the Rahaman et al. "spectral bias" result).
3. **Hierarchical sampling** — a "coarse" network determines where density is; a "fine" network samples more densely there.
4. **Photometric loss** — `||C_predicted − C_ground_truth||²` back-propagated through the renderer.

Performance of vanilla NeRF: 1–2 days per scene on a V100; photorealistic novel view synthesis on Blender synthetic objects + LLFF forward-facing scenes.

**Two years of follow-up fixed the limits of vanilla NeRF** — training time, large scenes, aliasing, dynamic scenes. The modern engineer must know the seminal variants.

## The seminal NeRF variants

### Mip-NeRF — anti-aliasing

[**Mip-NeRF** (Barron et al., ICCV 2021, [arXiv:2103.13415](https://arxiv.org/abs/2103.13415))](https://arxiv.org/abs/2103.13415). Replaces rays with cone-cast frustums; integrates positional encoding over the frustum rather than a point. The fix for aliasing when the image is rendered at multiple scales (e.g., close-up and distant views of the same scene).

[**Mip-NeRF 360** (Barron et al., CVPR 2022, [arXiv:2111.12077](https://arxiv.org/abs/2111.12077))](https://arxiv.org/abs/2111.12077). Unbounded 360° scenes via a non-linear space contraction; the first NeRF to reliably reconstruct outdoor / inside-out captures.

### NeRF-W — in-the-wild, variable lighting

[**NeRF-W** (Martin-Brualla et al., CVPR 2021, [arXiv:2008.02268](https://arxiv.org/abs/2008.02268))](https://arxiv.org/abs/2008.02268). Per-image appearance embeddings + transient-object modelling. Enables NeRF on Flickr-sourced landmarks where every image has different lighting and tourists.

### Instant-NGP — the compute breakthrough

[**Instant Neural Graphics Primitives with a Multiresolution Hash Encoding** (Müller, Evans, Schied, Keller, SIGGRAPH 2022 best paper, [arXiv:2201.05989](https://arxiv.org/abs/2201.05989))](https://arxiv.org/abs/2201.05989). NVIDIA Toronto / Munich.

The breakthrough: **replace positional encoding + large MLP with a small MLP + a multi-resolution hash grid**.

- **Hash grid.** Points in space are mapped to features via a hash function at `L = 16` resolution levels. Each level stores `T = 2^19` trainable feature vectors of size `F = 2`.
- **Small MLP.** Takes the concatenated hash features (dim `L · F = 32`) → 2–3 layers of 64 units → `(c, σ)`.
- **Occupancy grid.** Precomputed empty-space skipping; rays only sample where there is matter.
- **Fused CUDA kernels.** [`tiny-cuda-nn`](https://github.com/NVlabs/tiny-cuda-nn) ships the fully-fused MLP + hash grid; order-of-magnitude speedup over naive PyTorch.

Result: **1–5 minutes per scene** on an RTX 3090 for photorealistic NeRF. The paper that made NeRF production-viable.

Reference code: [`NVlabs/instant-ngp`](https://github.com/NVlabs/instant-ngp). The C++/CUDA binary ships a GUI and a training CLI.

### Nerfacto — the nerfstudio shipping default

[**Nerfacto** is nerfstudio's integrated default method](https://docs.nerf.studio/nerfology/methods/nerfacto.html). Composes:
- Instant-NGP's hash encoding (via [`tcnn`](https://github.com/NVlabs/tiny-cuda-nn)).
- Mip-NeRF 360's space contraction.
- Proposal-network sampling ([Mip-NeRF 360](https://arxiv.org/abs/2111.12077)).
- Per-image appearance embeddings ([NeRF-W style](https://arxiv.org/abs/2008.02268)).
- Pose refinement during training ([BARF](https://arxiv.org/abs/2104.06405) / [NeRF−−](https://arxiv.org/abs/2102.07064)).

Nerfacto is the staff-level default for "reconstruct this real-world capture" in 2024. It handles unbounded scenes, in-the-wild lighting, and imperfect COLMAP poses out of the box.

### Zip-NeRF — the current quality SOTA

[**Zip-NeRF** (Barron et al., ICCV 2023, [arXiv:2304.06706](https://arxiv.org/abs/2304.06706))](https://arxiv.org/abs/2304.06706). Combines Mip-NeRF's frustum-integrated encoding with Instant-NGP's hash grid; introduces multi-sampling + anti-aliasing techniques. Current SOTA on Mip-NeRF 360 benchmark; the quality ceiling when compute is not the constraint.

### Other variants worth recognizing

| Variant | Contribution | Reference |
|---|---|---|
| **TensoRF** | Factorized tensor representation, no MLP | [Chen et al., ECCV 2022, arXiv:2203.09517](https://arxiv.org/abs/2203.09517) |
| **Plenoxels** | Pure voxel grid, no neural network | [Fridovich-Keil et al., CVPR 2022, arXiv:2112.05131](https://arxiv.org/abs/2112.05131) |
| **K-Planes** | Factorised plane representation; extends to dynamic scenes | [Fridovich-Keil et al., CVPR 2023, arXiv:2301.10241](https://arxiv.org/abs/2301.10241) |
| **DVGO / Direct Voxel Grid** | Grid-first, fast training | [Sun et al., CVPR 2022, arXiv:2111.11215](https://arxiv.org/abs/2111.11215) |
| **NeuS / VolSDF** | SDF representation instead of density; clean mesh extraction | [Wang et al., NeurIPS 2021, arXiv:2106.10689](https://arxiv.org/abs/2106.10689) |
| **D-NeRF / HyperNeRF / Nerfies** | Dynamic / deformable scenes | [Pumarola et al., CVPR 2021, arXiv:2011.13961](https://arxiv.org/abs/2011.13961); [Park et al., SIGGRAPH Asia 2021, arXiv:2106.13228](https://arxiv.org/abs/2106.13228) |
| **BARF, NeRF--** | Joint training of NeRF + camera poses (no accurate COLMAP needed) | [Lin et al., ICCV 2021, arXiv:2104.06405](https://arxiv.org/abs/2104.06405); [Wang et al., 2021, arXiv:2102.07064](https://arxiv.org/abs/2102.07064) |
| **PixelNeRF, MVSNeRF, IBRNet** | Few-view / zero-shot NeRF from a sparse set of images | [Yu et al., CVPR 2021, arXiv:2012.02190](https://arxiv.org/abs/2012.02190) |
| **Block-NeRF** | City-scale NeRF decomposed into blocks | [Tancik et al., CVPR 2022, arXiv:2202.05263](https://arxiv.org/abs/2202.05263) |

## nerfstudio — the production harness

[**nerfstudio**](https://docs.nerf.studio/) ([Tancik et al., SIGGRAPH 2023, arXiv:2302.04264](https://arxiv.org/abs/2302.04264)), [`nerfstudio-project/nerfstudio`](https://github.com/nerfstudio-project/nerfstudio), is the maintained, modular, open-source harness every production NeRF pipeline ships on in 2024. Treat it as the NeRF-world analogue of MMDetection or Detectron2.

### What nerfstudio provides

- **Data-processing pipeline** — `ns-process-data` runs COLMAP (or hloc, or external Polycam / Record3D / Kiri Engine exports) → nerfstudio `transforms.json`.
- **Unified training interface** — `ns-train nerfacto`, `ns-train instant-ngp`, `ns-train tensorf`, `ns-train splatfacto` (3DGS, chapter 09), etc.
- **Live Viser-based viewer** — real-time rendered view during training; interactive camera.
- **Camera-path authoring + export** — `ns-render` for video renderouts.
- **Checkpointing + resume + CLI configs** — consistent across methods.
- **Export** — point cloud, mesh (via `ns-export`), video, camera trajectory.

### The minimal nerfstudio workflow

```bash
# 1. Preprocess — COLMAP + transforms.json
ns-process-data images --data ./raw_images --output-dir ./scene

# 2. Train Nerfacto (default) for ~30 minutes on a 3090
ns-train nerfacto --data ./scene

# 3. Live viewer at http://localhost:7007 (Viser)

# 4. Render a camera path to video
ns-render camera-path --load-config ./outputs/scene/nerfacto/<timestamp>/config.yml \
                     --camera-path-filename ./scene/camera_paths/path.json \
                     --output-path ./render.mp4

# 5. Export mesh
ns-export poisson --load-config ./outputs/scene/nerfacto/<timestamp>/config.yml \
                  --output-dir ./mesh
```

The staff-level reason to adopt nerfstudio instead of hand-rolling Instant-NGP:
- One data pipeline consumed by **every** method (Nerfacto, Instant-NGP, 3DGS, variants).
- Versioned configs; reproducible experiments.
- The viewer is non-negotiable in the authoring / QA loop.
- Methods ship as plugins; evaluating a new paper is a one-line swap.

### Nerfstudio data conventions — the convention wall

nerfstudio uses a **different camera-axis convention than OpenCV / COLMAP**:

- OpenCV / COLMAP: `+x` right, `+y` down, `+z` **forward** (into scene).
- nerfstudio / OpenGL / Blender: `+x` right, `+y` up, `+z` **back** (out of camera).

Every converter applies this flip. Chapter 05 flagged it; here it is the first thing to check if the NeRF renders mirrored / inverted.

[Full convention reference](https://docs.nerf.studio/quickstart/data_conventions.html).

## Operational tuning — when NeRF breaks

### Training-time failure modes

- **Explodes / NaN in first 500 iterations.** Learning rate too high, or hash-grid T too small for scene size, or `aabb_scale` not set. Fix: reduce lr, bump `aabb_scale`, increase `max_num_iterations`.
- **Floaters** — spurious density high above / outside the scene. Classic NeRF artefact. Fix: **distortion regularisation** ([Mip-NeRF 360 Eq. 15](https://arxiv.org/abs/2111.12077)) — nerfacto ships it on by default; tune its weight.
- **Plate-like artefacts** — scene appears to be made of flat planes. The *bias* of hash-grid representations for large-scale unbounded scenes. Fix: Mip-NeRF 360 space contraction or Zip-NeRF's multi-sampling.
- **Blurry reconstruction** — camera poses are bad. Chapter 05 guidance; validate COLMAP mean reprojection error ≤ 1 px before training a NeRF.
- **Inside-looking-out capture becomes inside-looking-in.** The capture is of the **outside** of a bounded object, but the NeRF thinks it is inside an unbounded scene. Fix: the `--pipeline.model.collider-params` scene-box in nerfacto.
- **Textures bleed between surfaces close together.** Fix: lower proposal-network sampling depth; higher max level in the hash encoding.

### Evaluation

The standard metrics:
- **PSNR** (Peak Signal-to-Noise Ratio) on held-out views — the headline number.
- **SSIM** (Structural Similarity).
- **LPIPS** ([Zhang et al., CVPR 2018, arXiv:1801.03924](https://arxiv.org/abs/1801.03924)) — learned perceptual similarity, correlates better with human evaluation than PSNR.
- **Depth error** against ground-truth depth (if available).

`ns-eval` runs these. Report **all three** (PSNR, SSIM, LPIPS) — a NeRF with high PSNR and bad LPIPS is a familiar failure (over-smooth).

### Scaling + splitting

- **Single scene max ~500k points, ~1000 images** on a 24 GB GPU with Nerfacto. Beyond this, split into blocks ([Block-NeRF](https://arxiv.org/abs/2202.05263) pattern).
- **Dense captures (video)** need temporal subsampling: 1 frame every 0.5 s is usually dense enough.
- **Very sparse captures (< 10 images)** — vanilla NeRF fails; use PixelNeRF or MASt3R-based few-view variants.

## Where NeRF goes — the uses in 2024

- **VFX + content creation.** Real-world capture → NeRF / mesh for digital twins, product visualisation, film pre-viz.
- **Simulation data for autonomy + robotics.** Captured scenes → NeRF → render arbitrary new camera / LiDAR views for training. Reference: NVIDIA Omniverse / Replicator, [UniSim](https://arxiv.org/abs/2308.01898).
- **Novel-view synthesis for mapping / inspection.** Drone capture → NeRF → inspect from any angle.
- **AR anchor / localisation.** NeRF as a dense map for visual relocalisation.
- **Scientific imaging.** Microscopy, medical ([Neural Attenuation Fields](https://arxiv.org/abs/2202.01020)).

The 2024 operating reality: **for interactive-render product surfaces, 3D Gaussian Splatting (chapter 09) has largely displaced NeRF.** NeRF retains the edge in:
- Scene representations that must be queried at arbitrary resolution (no blob-count ceiling).
- SDF / mesh extraction paths (NeuS, VolSDF).
- Dynamic scenes with heavy deformation.
- Compact storage (a NeRF is 10–100× smaller than a 3DGS for the same scene).

Chapter 09 pins the staff-level NeRF-vs-3DGS defence.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Mildenhall et al. — [NeRF (ECCV 2020)](https://arxiv.org/abs/2003.08934) | The founding paper; carry the volume-rendering integral on reflex | 2 h |
| Barron et al. — [Mip-NeRF (ICCV 2021)](https://arxiv.org/abs/2103.13415) + [Mip-NeRF 360 (CVPR 2022)](https://arxiv.org/abs/2111.12077) | Anti-aliasing + unbounded scenes | 90 min |
| Müller et al. — [Instant-NGP (SIGGRAPH 2022)](https://arxiv.org/abs/2201.05989) | Multiresolution hash encoding + fused CUDA; the compute breakthrough | 90 min |
| Barron et al. — [Zip-NeRF (ICCV 2023)](https://arxiv.org/abs/2304.06706) | The current quality SOTA | 60 min |
| Martin-Brualla et al. — [NeRF-W (CVPR 2021)](https://arxiv.org/abs/2008.02268) | In-the-wild lighting + transient objects | 45 min |
| Wang et al. — [NeuS (NeurIPS 2021)](https://arxiv.org/abs/2106.10689) | SDF-based NeRF; the clean mesh-extraction path | 60 min |
| Lin et al. — [BARF (ICCV 2021)](https://arxiv.org/abs/2104.06405) | Joint pose + NeRF training; what makes nerfacto robust to COLMAP errors | 45 min |
| Tancik et al. — [nerfstudio (SIGGRAPH 2023)](https://arxiv.org/abs/2302.04264) | The production harness | 60 min |
| [nerfstudio docs](https://docs.nerf.studio/) | CLI, methods, data conventions, viewer | 2 h |

## Summary

- NeRF = `(x, y, z, d) → (c, σ)` learned by volume-rendering + photometric loss. Carry the volume-rendering integral.
- Four seminal variants to carry: **Mip-NeRF** (anti-aliasing), **Mip-NeRF 360** (unbounded scenes), **Instant-NGP** (hash grid, compute breakthrough), **Zip-NeRF** (current quality SOTA).
- Ship on **nerfstudio** with Nerfacto as the default; swap in Instant-NGP or Zip-NeRF as needed. Mind the camera-axis convention flip vs COLMAP.
- Operationally: `aabb_scale`, distortion regularisation, scene-box collider, and COLMAP pose quality are the four knobs that fix most failures.
- NeRF retains the edge over 3DGS in: arbitrary-resolution query, SDF / mesh extraction, dynamic scenes, compact storage; chapter 09 pins the full defence.
