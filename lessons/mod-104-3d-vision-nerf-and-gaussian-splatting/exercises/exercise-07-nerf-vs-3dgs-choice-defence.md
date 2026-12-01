# exercise-07: NeRF vs 3DGS — The Staff-Level Choice Defence

**Estimated effort:** 2 hours.

## Objective

Write the **defended one-pager** that the chapter 09 decision template is designed to produce. Pick a real deployment scenario; walk its five axes (render latency, quality, storage, editability, dynamic / mesh support); defend a specific method + library + evaluation protocol, including rejected alternatives and known risks.

This is the artefact a product review, an architecture review, or a hiring-loop take-home for a staff-level CV role will ask for. It is also the artefact the perception-contract handoff (chapter 10) compiles against.

## Prerequisites

- Chapter 08 (NeRF + Instant-NGP + nerfstudio).
- Chapter 09 (3DGS + the five-axis defence).
- Chapter 10 (perception contract) — the defence must be compatible with the contract template.
- Exercises 05 and 06 completed, **or** a working knowledge of the Mip-NeRF 360 / Tanks and Temples benchmark numbers.

## Problem statement

Pick **one** scenario. Each is realistic and under-specified in a way that forces you to pin down assumptions — just like a real architecture review.

- **A. VFX pre-visualisation on set.** Film production, mid-sized stage, 20 scenes per project. Each scene is captured with a 24 MP DSLR, 60–100 images, static. Target: hero-quality interactive novel-view at 4K@60 fps on an on-set workstation (RTX 6000 Ada). Scene-count scale: 10 per week. Downstream consumer: Unreal Engine 5 virtual production.
- **B. Browser-delivered architectural walkthrough.** Real-estate SaaS. Each listing is captured via phone (100–200 photos). Downstream: a web viewer that must load in < 5 s on a residential connection and render at 60 fps on a mid-tier laptop. Scene-count scale: 1000+ per week. Dynamic content: none (static interiors).
- **C. Robot training data generation.** Warehouse-robotics simulator. Each scene is a real warehouse, captured by a sensor-rig robot with mono + stereo + IMU + sparse LiDAR. Downstream: a simulator that renders arbitrary camera + LiDAR trajectories to train perception models. Scene-count scale: 20 warehouses, ~1 TB of sensor data each. Dynamic content: none during capture; movable boxes / pallets added procedurally in sim.
- **D. Cultural-heritage digitisation.** Museum capture, single artefact, 200 photos from all angles. Downstream: a web viewer AND a 3D-printable mesh. Scene-count scale: 50 artefacts / year. Scientific-imaging quality required (sub-mm accuracy desirable).
- **E. Dynamic humans / free-viewpoint sport.** Live event capture. 32 synchronised 4K cameras around a performance area. Downstream: free-viewpoint playback to an app at variable bitrate. Scene-count scale: ~10 events / month. Dynamic content: yes, humans in motion.
- **F. AR anchor / relocalisation at city scale.** Outdoor AR. A city district (~1 km²) captured incrementally over time with wearable phones. Downstream: real-time 6-DoF pose recovery against this map at 30+ Hz on a consumer phone. Scene-count scale: one, growing. Dynamic content: ignored for this exercise.

## Deliverable

A single `defence.md`, no more than one page (500–700 words). Use the chapter-09 template verbatim and fill every field with a concrete, defended value — no `TBD`, no "it depends."

The template fields (repeated here for ease):

1. **Scene / capture profile** — what the inputs look like (image count, FoV, lighting, dynamic / static, thin structures).
2. **Downstream consumer** — what reads the output; what format they want.
3. **Render-latency budget** — ms per frame at resolution.
4. **Download-size budget** — MB per scene end-to-end.
5. **Training-compute budget** — GPU-hours per scene.
6. **Scene-count scale** — one / 10 / 1000 / city-scale.
7. **Chosen method** — specific method (Nerfacto / Instant-NGP / Zip-NeRF / Splatfacto / Mip-Splatting / 2DGS / Scaffold-GS / 4D-GS / NeuS / ...).
8. **Chosen library** — the exact shipping library (gsplat / nerfstudio + splatfacto / nerfacto / tiny-cuda-nn / the Inria reference / ...).
9. **Rejected alternatives (at least two)** — one from the *opposite* family (if you picked NeRF, reject a 3DGS variant; if you picked 3DGS, reject a NeRF variant), each with a concrete reason citing a benchmark number or a known failure mode from chapter 09.
10. **Known risks** — three risks with mitigations, drawn from chapter 08/09 failure modes.
11. **Peer costs** — what `training-pipeline-engineer` schedules, what `ai-infra-performance` tunes for inference, what `cv-data-engineer` captures / annotates.
12. **Evaluation protocol** — held-out view count, metrics (PSNR + SSIM + LPIPS at a minimum; plus any application-specific), and the acceptance threshold.
13. **Perception-contract compatibility** — one or two sentences on how the chosen output fits under chapter 10's contract template.

## Starter guidance

- The decision is **not** always 3DGS even though it is the 2024 default. For scenario B, download size favours Instant-NGP or Compact-3DGS over vanilla Splatfacto. For scenario D, mesh accuracy + sub-mm scientific imaging favours NeuS. For scenario E, dynamic content favours 4D-GS.
- Pin **numbers** — "Mip-Splatting PSNR 28.2 on bicycle scene in Mip-NeRF 360" is defensible; "3DGS looks better" is not.
- Rejected alternatives are where you earn trust. Citing a concrete limitation (e.g., "rejected Zip-NeRF because its 30+ min/scene training does not fit the 20/week cadence in scenario A even on an RTX 6000 Ada") beats hand-waving.
- Think about **what changes in six months**. If 3DGS still dominates the benchmarks but the relevant variant is new, pin the exact variant you would re-evaluate.
- Use the five-axis table from chapter 09 as the spine of your argument. Every axis gets a sentence.
- For scenario C and F, name the chapter-10 contract fields explicitly — these are the ones where the scene becomes a perception input to a downstream system.

## Acceptance criteria

A reviewer reading `defence.md`:

1. Identifies the scenario + the chosen method in the first 30 seconds.
2. Finds every template field (1–13) filled with a concrete value.
3. Challenges the pick on **one** axis (e.g., "why not Zip-NeRF?") and finds the answer in rejected alternatives.
4. Challenges the pick on **a second** axis (e.g., "what happens in six months?") and finds it addressed in known risks or the evaluation protocol.
5. Agrees that another CV engineer could stand this up with your `defence.md` + a training-job-contract (the mod-102 chapter-07 template).

Self-check: pretend you are the `training-pipeline-engineer` (peer, L25) tasked with scheduling this training. What is the **one** thing you would need added before you can submit the job? If there is one, your defence is incomplete.

## Stretch goals

- Write defences for a **second** scenario — the staff-level muscle is across surfaces, not deep in one.
- Add a **"what we would ship in year 2"** paragraph that references which part of chapter 09 you expect to re-visit (e.g., "when Hierarchical-GS matures past preview, re-evaluate for scenario F's city scale").
- Draft the **three-slide version** of your defence (title / method / defence) — the format that actually survives a product review.
- Draft the **perception-contract YAML** (chapter 10 template) for the chosen output end-to-end, not just the compatibility sentence.
- Write the **training-job-contract** that a `training-pipeline-engineer` would submit on your behalf, bundled with the defence as a single PR.
- Draft **three Grafana panel sketches** — the observability signals the module would expose at runtime (asset coverage, render-latency P99, user-reported-regression rate). This previews chapter 07 of mod-108.
