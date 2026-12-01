# 3D Gaussian Splatting and the NeRF-vs-3DGS Staff-Level Choice

## Why this matters

**3D Gaussian Splatting (3DGS)** replaced NeRF as the default photorealistic-scene representation for interactive-render applications in 2024. The technology — introduced in [**"3D Gaussian Splatting for Real-Time Radiance Field Rendering"** (Kerbl, Kopanas, Leimkühler, Drettakis — Inria, SIGGRAPH 2023 best paper, arXiv:2308.04079)](https://arxiv.org/abs/2308.04079) — hit three practical targets NeRF could not:

- **Training in minutes**, not hours, on commodity GPUs.
- **Rendering at 100+ fps**, even on consumer hardware, even at 1080p+.
- **An explicit, editable primitive** — millions of anisotropic 3D Gaussians — that composes with meshes, physics, and downstream editing in ways a volumetric MLP cannot.

Within a year, 3DGS has become the default for VFX capture, digital twins, free-viewpoint video, and every large-scale "real-world to interactive-render" product. A staff-altitude CV engineer must ship 3DGS, know the half-dozen variants that matter, and **defend the choice between NeRF and 3DGS per quality / compute / render-latency budget**. This chapter is that two-part body.

## What 3DGS is

The scene is represented as a set of **3D Gaussian primitives** `{G_i}_{i=1..N}`, each parameterised by:

- **Position** `μ_i ∈ ℝ^3`.
- **Anisotropic covariance** `Σ_i ∈ ℝ^{3×3}`, parameterised as rotation `R_i` + scale `s_i` so it stays positive-definite: `Σ = R S S^T R^T`.
- **Opacity** `α_i ∈ (0, 1)`.
- **Colour** `c_i`, stored as **spherical harmonic coefficients** up to order 3 (16 coefficients per RGB channel) for view-dependent appearance.

Per Gaussian: 59 scalars (3 position + 3 scale + 4 rotation quaternion + 1 opacity + 48 SH coefficients). A typical scene reconstructs with **200k–5M** Gaussians.

### Differentiable rasterisation — the SIGGRAPH 2023 contribution

The paper's technical breakthrough is a **differentiable tile-based rasteriser** that:

1. **Projects** each 3D Gaussian to 2D screen-space by linearising the projective transform → 2D Gaussian with covariance `Σ_2D`.
2. **Tiles** the screen (16×16 pixel tiles); per tile, finds the Gaussians overlapping it; sorts them by depth.
3. **Alpha-composites** Gaussians front-to-back per pixel:

```
C_pixel = Σ_i  c_i · α_i · G_2D(μ_i, Σ_i, pixel) · Π_{j<i} (1 − α_j · G_2D_j)
```

All differentiable. The gradient flows back into every Gaussian's position, covariance, opacity, and SH coefficients. Training is just stochastic gradient descent on the per-image photometric loss, no volume-rendering integral, no MLP evaluation per sample.

### Adaptive density control

The algorithmic novelty beyond rasterisation: during training, **Gaussians are cloned, split, or pruned** based on gradient magnitude and size:

- Large gradient + small Gaussian → clone to cover under-reconstructed area.
- Large gradient + large Gaussian → split into two smaller ones.
- Low opacity after sufficient training → prune.

This is what makes 3DGS adaptive to scene complexity — dense surfaces get more Gaussians; empty regions stay empty.

### What this buys you

| Attribute | NeRF (Instant-NGP, Nerfacto) | 3DGS |
|---|---|---|
| Training time per scene | 5 min – 1 h on 3090 | 15 min – 1 h on 3090 |
| Interactive-view render FPS | 1–30 fps at 1080p (hash-grid NeRF) | 100–300+ fps at 1080p |
| Storage | 50–500 MB per scene | 300 MB – 5 GB per scene |
| Rendering compute per frame | ~1 ms (hash grid) to ~100 ms (vanilla) | ~3–10 ms |
| Memory during training | 8–24 GB on 3090 | 16–40 GB on 3090 |
| Exportable to a 3D engine (Unity / Unreal) | Needs mesh extraction (lossy) | Native (3DGS plugins exist for every engine) |

**3DGS is the interactive-render winner. NeRF retains the arbitrary-resolution / compact-storage / dynamic-scene edge.**

## Variants of 3DGS a staff CV engineer must recognize

The frontier moves quickly; as of 2024/2025, the shortlist:

### Mip-Splatting — anti-aliasing + multi-scale

[**Mip-Splatting** (Yu, Chen, Antic, Peng, Niemeyer, Kerbl, Geiger, CVPR 2024 best student paper, arXiv:2311.16493)](https://arxiv.org/abs/2311.16493). Adds a 3D low-pass filter + 2D Mip-filter to prevent aliasing when the scene is rendered at different scales. The default anti-aliasing fix for any 3DGS you ship.

### 2D Gaussian Splatting (2DGS) — flat surface primitives

[**2D Gaussian Splatting for Geometrically Accurate Radiance Fields** (Huang et al., SIGGRAPH 2024, arXiv:2403.17888)](https://arxiv.org/abs/2403.17888). Replaces 3D Gaussians with 2D oriented disks. Better geometric accuracy (surface reconstruction) at modest render-quality cost. Ship when the goal is a **high-quality mesh** extracted from the Gaussians.

### Scaffold-GS and Hierarchical-GS — large / city-scale

[**Scaffold-GS** (Lu et al., CVPR 2024, arXiv:2312.00109)](https://arxiv.org/abs/2312.00109) uses a sparse anchor grid to spawn view-conditional Gaussians. Large-scene memory win.

[**Hierarchical 3D Gaussian Splatting** (Kerbl et al., SIGGRAPH 2024, arXiv:2406.12080)](https://arxiv.org/abs/2406.12080) — multi-level hierarchy for very large scenes (streets, buildings).

### 4D / Dynamic Gaussian Splatting

- [**4D Gaussian Splatting** (Wu et al., CVPR 2024, arXiv:2310.08528)](https://arxiv.org/abs/2310.08528) — Gaussians with time-dependent parameters for dynamic scenes.
- [**Deformable 3D Gaussians** (Yang et al., CVPR 2024, arXiv:2309.13101)](https://arxiv.org/abs/2309.13101) — deformation field over a canonical Gaussian set.
- [**Dynamic 3D Gaussians** (Luiten et al., 3DV 2024, arXiv:2308.09713)](https://arxiv.org/abs/2308.09713).

Ship for free-viewpoint video, dynamic scene capture, animated digital-twin surfaces.

### Compressed / compact 3DGS

- [**Compact-3DGS** (Lee et al., CVPR 2024, arXiv:2311.13681)](https://arxiv.org/abs/2311.13681) — vector-quantised SH coefficients + residual compression. 10–30× storage reduction.
- [**LightGaussian** (Fan et al., NeurIPS 2024, arXiv:2311.17245)](https://arxiv.org/abs/2311.17245) — pruning + quantisation.
- [**Self-Organising Gaussians** (Morgenstern et al., 2024)](https://arxiv.org/abs/2312.13299).

Ship when the client / mobile download size matters.

### SuGaR, 3DGS-Mesh — mesh extraction

[**SuGaR** (Guédon & Lepetit, CVPR 2024, arXiv:2311.12775)](https://arxiv.org/abs/2311.12775) and follow-ups — extract a mesh from a 3DGS reconstruction, optionally refine. The production path when the downstream consumer is a traditional 3D engine that expects meshes.

## Shipping libraries

| Library | Scope | Pick when |
|---|---|---|
| [**gaussian-splatting**](https://github.com/graphdeco-inria/gaussian-splatting) (Inria / GraphDeco) | Reference implementation of the SIGGRAPH 2023 paper | Research baseline; the paper's canonical code |
| [**gsplat**](https://github.com/nerfstudio-project/gsplat) | PyTorch-first, modular, CUDA-accelerated rasterisation | **Staff-level default**: integrated with nerfstudio, fast, maintained, [paper](https://arxiv.org/abs/2409.06765) |
| [**OpenSplat**](https://github.com/pierotofy/OpenSplat) | CPU-capable fork of 3DGS, portable | CPU-only or portable binary |
| [**Brush**](https://github.com/ArthurBrussee/brush) | WebGPU + wgpu training + rendering | Browser-based, portable rendering |
| [**SplaTAM**](https://github.com/spla-tam/SplaTAM) | Real-time 3DGS-based SLAM | Online 3DGS reconstruction |
| [**Three.js / Luma AI**](https://lumalabs.ai/) viewer plugins | Web rendering of pre-trained 3DGS | Deploy to browser |

A 2024 production recipe:

- **Train** with **gsplat** inside **nerfstudio** (`ns-train splatfacto`). Same data pipeline as NeRF chapter — `ns-process-data images` → `transforms.json` → train.
- **Anti-alias** by default (Mip-Splatting).
- **Export** as `.ply` (the universal 3DGS container) with the 59 per-Gaussian attributes.
- **Deploy** to browser via Three.js / [Luma plugin](https://lumalabs.ai/docs/) or to a 3D engine via native 3DGS renderers.

```bash
# nerfstudio + splatfacto — the default 3DGS training command
ns-train splatfacto --data ./scene
# → ./outputs/scene/splatfacto/<ts>/nerfstudio_models/step-00030000.ckpt
# Export to a .ply for external viewers
ns-export gaussian-splat \
    --load-config ./outputs/scene/splatfacto/<ts>/config.yml \
    --output-dir ./export
```

## Operational knobs — when 3DGS breaks

- **Floaters / needles** — spurious tiny Gaussians above the scene. Fix: increase prune threshold, enable the Mip-Splatting anti-aliasing filter, tighten the clone / split criteria.
- **Over-densification** — Gaussian count explodes, memory OOMs. Fix: densification cadence + opacity reset schedule in the config.
- **Poor coverage from blurry training views** — camera motion blur, bad focus, low-light. Fix: filter training views by sharpness; use [per-image embedding](https://arxiv.org/abs/2403.11050) variants for lighting changes.
- **Texture bleeding at the boundary of close surfaces** — two surfaces 2 cm apart become one. Fix: increase SH order, decrease per-Gaussian scale max.
- **Thin structures missing** — power lines, antennae, fences — Gaussians cannot represent sub-pixel-width filaments cleanly. The structural limitation of 3DGS. If thin structures matter, use NeuS / NeRF variant or hybrid.
- **View-dependent artefacts** — ghosting, swimming at camera rotation. Fix: more diverse training views with elevation variation; higher SH order helps modestly.

Evaluation metrics are the same as NeRF: PSNR, SSIM, LPIPS on held-out views. The Mip-NeRF 360 benchmark is the common ground where NeRF and 3DGS compete directly.

## The NeRF-vs-3DGS staff-level choice

This is the defended choice every staff-level artefact in this module culminates in. Lay it out on five axes.

### 1. Render-time latency

- **3DGS wins.** 100–300+ fps at 1080p on a 3090 is routine; NeRF (even Instant-NGP) tops out at ~30 fps with equivalent quality.
- **NeRF wins** at tiny render resolutions / very low memory devices where the hash-grid NeRF binary is smaller than a 3DGS .ply.

### 2. Reconstruction quality (fixed training budget)

- Per Mip-NeRF 360 benchmark published numbers: **Zip-NeRF slightly beats 3DGS on PSNR; 3DGS beats Nerfacto / Instant-NGP**.
- 2DGS / Mip-Splatting match or exceed Zip-NeRF on most Mip-NeRF 360 scenes.
- For **thin structures, wires, foliage, water reflections**, NeRF (Zip-NeRF) retains the edge.
- For **large unbounded scenes**, 3DGS is competitive but needs Scaffold-GS / Hierarchical-GS at million-image scale.

### 3. Storage and distribution

- **NeRF (hash grid) wins.** 50–200 MB is typical. A browser can download one in seconds.
- **3DGS costs 300 MB – 5 GB** uncompressed; Compact-3DGS brings this to 30–300 MB but at some quality cost.

### 4. Editability and composability

- **3DGS wins.** Gaussians are explicit primitives — you can delete, move, scale, re-colour individual Gaussians. The DCC / VFX / game-engine workflow slots in.
- **NeRF is a black box.** Editing is research-stage.

### 5. Dynamic scenes, mesh extraction, SDF representation

- **NeRF (NeuS / VolSDF / K-Planes) wins** on SDF-based clean mesh extraction and on complex deformations.
- **3DGS gets dynamic via 4DGS / deformable-GS**, but the research is younger and outdoor scenes are harder.
- For **mesh extraction**, 2DGS + SuGaR is competitive but NeuS-family mesh is cleaner.

### The decision table

| Target product / use case | Default | Why |
|---|---|---|
| Interactive AR / VR novel-view at 90+ Hz | 3DGS | Render FPS floor; GPU memory is OK |
| Mobile / web browser novel-view | Compact-3DGS or Instant-NGP | Download size matters |
| Photorealistic hero shot for VFX / commercials | Zip-NeRF or Mip-Splatting | Peak PSNR + LPIPS |
| Digital-twin for a factory / industrial site | 3DGS (Hierarchical-GS for large) | Editable + composable with CAD |
| Free-viewpoint video of a scene | 4D-GS or K-Planes | Dynamic support |
| Clean mesh for 3D printing or game engine | 2DGS + SuGaR **or** NeuS | Mesh extraction |
| Scientific imaging (microscopy, CT) | NeRF / NeuS variants | Compact, SDF-friendly |
| Sim-to-real data generation for autonomy | 3DGS | Interactive camera-path + LiDAR raycasting is tractable |
| Compact online representation for a NeRF-SLAM | Instant-NGP (hash grid) | Memory floor; online updatability |

### What the decision table does NOT say

- "3DGS is always better" → wrong. Zip-NeRF still wins on PSNR + LPIPS on Mip-NeRF 360.
- "NeRF is dead" → wrong. SDF-based NeRF (NeuS) is the mesh-extraction production path.
- "Just use 3DGS and call it NeRF" → the term has a precise technical meaning; use it correctly in docs and external communication.

The staff-level defence in a product review is to walk through the five axes with concrete numbers from your capture, not hand-wave the field consensus.

## The staff-level defence one-pager — template

Fill this out for every 3D-reconstruction product review:

```
Scene / capture profile:   <N images, FoV, baseline, lighting, dynamic objects, thin structures>
Downstream consumer:       <AR headset / browser viewer / 3D engine / sim-data generator / mesh >
Render-latency budget:     <ms per frame> at <resolution>
Download size budget:      <MB>
Training-compute budget:   <GPU-hours per scene>
Scene-count scale:         <single demo / 10 / 1000 / city-scale>

Chosen method:             <3DGS / Mip-Splatting / Scaffold-GS / Zip-NeRF / NeuS / 4D-GS / ...>
Chosen library:            <gsplat in nerfstudio / instant-ngp / nerfacto / tiny-cuda-nn>

Rejected alternatives (at least two):
   - <method> rejected because <concrete reason, citing a number from Mip-NeRF 360 benchmark or your own ablation>
   - <method> rejected because ...

Known risks:
   - <risk> → <mitigation>
   - <risk> → <mitigation>

Peer costs:
   training-pipeline-engineer: <what jobs they schedule>
   ai-infra-performance:       <what inference-time kernels they tune>
   cv-data-engineer:           <what capture pipeline they maintain>

Evaluation protocol:
   held-out views: <N or %>
   metrics:        PSNR / SSIM / LPIPS reported on held-out
   plus:           <any application-specific metric — e.g., depth RMS against LiDAR>
```

Exercise 07 of this module turns this template into an authored artefact.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Kerbl et al. — [3D Gaussian Splatting (SIGGRAPH 2023)](https://arxiv.org/abs/2308.04079) | The paper every staff-level 3DGS engineer must have read | 2 h |
| Yu et al. — [Mip-Splatting (CVPR 2024)](https://arxiv.org/abs/2311.16493) | Anti-aliasing fix; default-on for new 3DGS | 60 min |
| Huang et al. — [2D Gaussian Splatting (SIGGRAPH 2024)](https://arxiv.org/abs/2403.17888) | Mesh-accurate variant | 60 min |
| Lu et al. — [Scaffold-GS (CVPR 2024)](https://arxiv.org/abs/2312.00109) + Kerbl et al. — [Hierarchical 3DGS (SIGGRAPH 2024)](https://arxiv.org/abs/2406.12080) | Large-scene variants | 90 min |
| Wu et al. — [4D-GS (CVPR 2024)](https://arxiv.org/abs/2310.08528) | Dynamic-scene variant | 60 min |
| Guédon & Lepetit — [SuGaR (CVPR 2024)](https://arxiv.org/abs/2311.12775) | 3DGS → mesh | 45 min |
| Lee et al. — [Compact-3DGS (CVPR 2024)](https://arxiv.org/abs/2311.13681) | Compression / storage | 45 min |
| Ye et al. — [gsplat library (2024, arXiv:2409.06765)](https://arxiv.org/abs/2409.06765) + [gsplat docs](https://docs.gsplat.studio/) | The production library + its API | 90 min |
| [SIGGRAPH 2024 3DGS course](https://3dgs-course.github.io/) and [state-of-the-art survey (Chen et al., 2024, arXiv:2401.03890)](https://arxiv.org/abs/2401.03890) | Field survey, annually refreshed | 2–3 h |

## Summary

- 3D Gaussian Splatting represents a scene as `N` anisotropic 3D Gaussians + SH view-dependent colour; differentiable tile-based rasterisation enables training in minutes and rendering at 100+ fps.
- Default stack in 2024: **gsplat + nerfstudio + Mip-Splatting**. Variants to carry: 2DGS (mesh), Scaffold-GS / Hierarchical-GS (large), 4D-GS (dynamic), Compact-3DGS (storage), SuGaR (mesh export).
- NeRF-vs-3DGS is a **five-axis defence**: render latency, reconstruction quality, storage, editability, dynamic / mesh support. 3DGS wins on render + edit; NeRF wins on compact storage + SDF mesh extraction + scientific imaging + dynamics with heavy deformation.
- The staff-level artefact is the defended one-pager; exercise 07 of this module asks you to author one.
- Chapter 10 pins the perception-contract handoff when either representation is the input to a downstream autonomy / robotics peer.
