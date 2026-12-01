# exercise-04: AR / XR Hand + Body Pose On-Device

**Estimated effort:** 4 hours.

## Objective

Ship an **on-device hand-tracking (or combined hand + body pose) pipeline** targeting an XR-class SoC, within a stated motion-to-photon latency budget. Compress + deploy an open hand-tracking (or body-pose) model via the [mod-109](../../mod-109-cv-model-compression-and-edge-deployment/) stack — [Core ML](https://developer.apple.com/documentation/coreml), [LiteRT](https://ai.google.dev/edge/litert), or [Qualcomm QNN](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk) / [AI Hub](https://aihub.qualcomm.com/) — and report the per-stage latency budget, per-skin-tone accuracy slice, and biometric-privacy posture. The exercise exercises chapter 05 (AR / XR CV) and composes with mod-108 (fairness) + mod-109 (edge deploy).

## Prerequisites

- Chapter 05 of this module; mod-109 chapters 06 + 07 for the deployment stack.
- An **access path to an XR-class target** — one of:
  - A Snapdragon-based Android phone + the [Qualcomm AI Hub](https://aihub.qualcomm.com/) public workflow (cloud profiling, no device needed at hand).
  - An Apple device with Core ML (an iPhone or a Mac M-series) + Xcode's [Core ML Performance Report](https://developer.apple.com/documentation/xcode/examining-the-machine-learning-model-used-by-an-app).
  - An Android phone + LiteRT with the GPU delegate.
  - A Meta Quest 3 / HoloLens 2 / Apple Vision Pro (if accessible); otherwise the above cloud-profiling paths are sufficient.
- [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) or [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) as the starting model.
- A small evaluation set — [AssemblyHands](https://assemblyhands.github.io/) sample, [HO-3D](https://www.tugraz.at/institute/icg/research/team-lepetit/research-projects/hand-object-3d-pose-annotation/hand-object-3d/) sample, or 100 self-collected diverse-condition samples with labels (MediaPipe own outputs can be used as **weak** labels for rapid prototyping, not as the final accuracy claim).

## Problem statement

### Part 1 — pick the task + target + budget

Pin these three choices at the top of the report:

1. **Task**: hand-landmark tracking, body-pose landmarking, or combined (holistic).
2. **Target SoC + runtime**: Snapdragon 8 Gen 3 (QNN), Apple M-series (Core ML / Neural Engine), or cross-mobile (LiteRT).
3. **Latency budget**: state your end-to-end perception budget (e.g., ≤10 ms for hand on a 90 Hz headset; ≤33 ms for body on a 60 Hz phone AR app). Cite chapter 05 and mod-109.

### Part 2 — compress the model to the target

1. Start with a MediaPipe / BlazePose / hand-landmarker reference model. Export to the target runtime (Core ML via `coremltools`, LiteRT via its built-in converter, or Qualcomm AI Hub via `qai-hub`).
2. **Run the quantisation ladder** from [mod-109 chapter 02](../../mod-109-cv-model-compression-and-edge-deployment/02-quantization-fp16-int8-int4.md): FP16 → INT8 PTQ static → (optional) INT8 QAT sketch (do not run; write the sketch).
3. Per rung, report:
   - **Accuracy** — Euclidean landmark error (MPJPE) or appropriate metric, with bootstrap CI.
   - **Model size on-disk.**
   - **Latency** on the target: use AI Hub cloud profiling, Core ML Xcode Performance Report, or LiteRT benchmark tool. Report p50 / p95 / p99.
   - **Energy** if the target supports it (optional).

### Part 3 — latency budget decomposition

Write a **per-stage latency budget table** for the chosen pipeline:

| Stage | Budgeted | Measured | Notes |
|---|---|---|---|
| Camera + ISP | ~5 ms | ? | Hardware |
| Model inference (NPU) | ? | ? | From Part 2 |
| Smoothing / gesture CPU | ? | ? | Kalman / 1-Euro |
| Delivery to OpenXR | ~1 ms | ? | IPC |
| **Total** | **≤ budget** | **?** | |

Compare the **measured total** to the **stated budget**. If you miss the budget, state honestly which stage is the bottleneck and what you would tune.

### Part 4 — fairness slice

Compile an eval set that spans **at least** these slices:

- **Skin tone** — at least 3 of the 6 Monk Skin Tone Scale levels ([Monk Skin Tone Scale](https://skintone.google/)). Document where samples came from and consent provenance.
- **Hand pose variety** (for hand task) — open / fist / point / pinch / cross-hand occlusion.
- **Lighting** — bright / dim / mixed.
- **Backgrounds** — plain / cluttered.

Report per-slice landmark error with CIs. Flag any slice with error ≥ 1.5× the overall mean; discuss.

### Part 5 — privacy + biometric posture

Author a half-page `privacy_posture.md`:

- Is any biometric data captured? (Yes — hand landmarks are biometric indicators; eye / face is explicitly biometric.)
- Where does inference run? (On-device, confirmed.)
- Does raw camera data leave the device? (For this exercise: no; confirm.)
- What consent flow would a production app need?
- Which jurisdictions' biometric rules apply (EU AI Act Annex III for biometric categorisation; GDPR's Article 9 special-category data; US state laws — Illinois BIPA, Texas CUBI, Washington HB 1493)?
- What dataset-consent provenance did you keep?

### Part 6 — the deliverable report

`xr_on_device_report.md`:

- Task + target + budget (Part 1).
- Compression ladder table (Part 2).
- Latency-budget decomposition with measured numbers (Part 3).
- Fairness-slice table (Part 4).
- `privacy_posture.md` incorporated or linked.
- **A defended "ship / don't ship" decision** — would you ship this today? If yes, against what caveats? If no, what gates do you require to close? Reference the budget, accuracy bar, and fairness analysis directly.
- **A pointer to the chapter 07 output contract stub** — the hand-landmark message schema you would publish via OpenXR, with latency and jitter fields.

## Requirements

1. **Pinned task + target + budget** at the top.
2. **At least 2 quantisation rungs** (FP16 + INT8 PTQ) deployed to the target.
3. **Per-rung** accuracy + size + latency with CIs.
4. **Latency-budget decomposition** with at least 4 stages.
5. **Fairness-slice table** across ≥ 3 skin-tone levels (or well-documented substitute if your eval set is limited) + pose variety.
6. **Privacy posture** half-page.
7. **Ship / don't ship decision** with caveats and gates.
8. **Chapter 07 output-contract stub** for the perception signal published to the runtime.
9. **Reproducibility** — all scripts, model artefacts, runtime versions pinned.

## Starter guidance

- **Qualcomm AI Hub** has a free tier that profiles models on Snapdragon devices in the cloud; this is the fastest path if you don't have a physical Snapdragon device. Follow the `qai-hub` [quickstart](https://app.aihub.qualcomm.com/docs/).
- **MediaPipe models** ship in LiteRT format by default; converting to Core ML or QNN requires the ONNX intermediate.
- Fairness datasets at scale are a sensitive topic; if you cannot source labelled diverse data, state the limitation and either (a) run your own small diverse collection with explicit consent, or (b) run on an open benchmark with documented limitations (AssemblyHands has limited diversity). Honesty about this is a requirement, not a flaw.
- **Latency numbers from the device** must be measured after model warm-up (50 inferences) at the target input size; do not report cold-start numbers. Mod-109 chapter 04 has the discipline.
- **For hand landmarks**, per-landmark Euclidean error (MPJPE normalised to hand size) is the common metric; `MediaPipe Studio` evaluates this on standard benchmarks. Document your metric clearly.
- **For the privacy posture**, EU AI Act [Article 5 + Annex III](https://artificialintelligenceact.eu/) is the current reference for biometric-categorisation restrictions. Cite the article number where applicable.

## Acceptance criteria

A reviewer can:

1. Clone the repo, follow the README, run the deployment script for the chosen target, and recover a timestamped latency measurement.
2. Open the compression table and verify the FP16 → INT8 accuracy / size / latency delta.
3. Read the latency-budget decomposition and understand whether the budget is met + which stage is the bottleneck.
4. Open the fairness table and see per-slice numbers with CIs and the error-ratio flags.
5. Read `privacy_posture.md` and confirm the biometric posture is documented.
6. Read the ship / don't ship decision and understand its rationale.

Self-check: hand the ship-decision page to a privacy-sensitive stakeholder (or yourself with that hat on) and ask "would I let this into a customer's house?" If the answer requires undocumented context, revise.

## Stretch goals

- Add **eye-tracking stub**: sketch (do not implement unless you have hardware) the second pipeline that would feed foveated rendering — IR input, pupil / glint estimation, gaze vector, calibration-per-user. Half a page.
- Run the **full QAT loop** (not a sketch) on the hand model with a small distillation teacher (MediaPipe-full vs MediaPipe-lite) and report the regained accuracy.
- Deploy the same model to **two** targets (e.g., Core ML on Apple + QNN on Snapdragon) and compare the latency / accuracy trade-off per target. Tie back to mod-109 chapter 08's build-vs-adopt matrix.
- Author a **test-user protocol** for in-person user studies — how would you measure "does the user feel the hand-tracking is responsive?" The answer is qualitative and ergonomic; perception metrics are necessary but not sufficient.
- Hand the report to a colleague playing a privacy-skeptical reviewer; log what they push back on and tighten the posture.
