# exercise-02: Production Perception Stack Block Diagram

**Estimated effort:** 2 hours.

## Objective

Draw the end-to-end production perception stack for a concrete deployment scenario, annotate each block with the technology choices and the key trade-off at that block, and defend one deliberate block-level design decision in prose. This exercise forces the chapter-02 diagram from "I can recognise it" into "I can draw it and defend it in a review."

## Prerequisites

- Chapter 02 ([`../02-production-perception-stack-overview.md`](../02-production-perception-stack-overview.md)).
- Chapter 03 ([`../03-sensors-calibration-and-synchronisation.md`](../03-sensors-calibration-and-synchronisation.md)).
- Chapter 04 ([`../04-handoff-contracts-with-downstream-teams.md`](../04-handoff-contracts-with-downstream-teams.md)).
- Resources — specifically the DeepStream, MMDetection, Detectron2, Ultralytics, and Autoware reference pipelines.

## Problem statement

Pick one of the deployment scenarios below (or propose your own and justify it in a sentence). For the scenario, produce:

1. **A labelled block diagram.** The seven blocks of chapter 02, in your drawing tool of choice (Excalidraw, Draw.io, Mermaid, hand-drawn-and-scanned, plain text — the medium is not the point; the clarity is). Each block labelled with:
   - The specific technology / library / model family / standard chosen for that block.
   - The one-line justification for the choice (what alternative you rejected and why).
   - The known limit — what will break first if the system is pushed outside its intended operating envelope.
2. **A latency budget.** Allocate the end-to-end latency budget across blocks 1–6. Numbers must sum to the scenario's target. Call out any block that is currently over-budget by more than 20% as a risk.
3. **A written defence.** 300–500 words choosing one block-level trade-off and defending it in prose. Must address: what the alternative was, why you rejected it, what evidence (benchmark result, operating constraint, regulatory shape) backed the decision, and what you would need to see to change your mind.
4. **The handoff contract pointer.** For the block-5 output, name the primary downstream consumer and point to the contract schema (your own sketch, or an existing prior-art schema from chapter 04's reference list) you would use.

### Scenarios

- **A. AV highway stack.** Target: public-road Level-4 on US interstates. Sensors: 7-camera surround + 2 front LiDAR + 4 imaging radar + IMU + GNSS. Latency target: ≤ 100 ms end-to-end perception.
- **B. Warehouse pick-and-place robot.** Target: picking from mixed-SKU totes at 60 picks/hour. Sensors: 1 global-shutter RGB + 1 stereo module + 1 IMU. Latency target: ≤ 50 ms per frame; grasp inference every second frame.
- **C. XR headset passthrough + hand tracking.** Target: motion-to-photon ≤ 20 ms; hand-tracking latency ≤ 30 ms. Sensors: 4 global-shutter grayscale cameras + 2 RGB passthrough cameras + 1 IMU + 1 ToF depth.
- **D. Retail store analytics.** Target: 32-camera store, shopper tracking + shelf-stock audit. Latency target: 1 Hz analytic refresh; 10 Hz tracking.
- **E. Radiology triage SaMD.** Target: FDA-cleared CT triage for intracranial-haemorrhage detection. Sensors: hospital PACS CT studies. Latency target: ≤ 60 seconds from study arrival to triage flag.
- **F. Earth-observation deforestation monitor.** Target: continent-scale weekly change-detection over Sentinel-2. Sensors: satellite imagery only. Latency target: 72-hour ingest-to-alert.

## Requirements

- Diagram covers *all seven* blocks (sensor array, calibration + sync, preprocessing + augmentation, backbone + heads, post-processing + tracking + fusion, deployment, monitoring + retraining). Skipping a block is wrong even if "it's trivial" — annotate it as trivial, do not omit it.
- Monitoring + retraining feedback edges are explicitly drawn, not implicit.
- Every technology choice must be real (a paper, a library, a product, a standard that exists). Do not invent a novel method.
- Latency numbers must be physically plausible; cite a benchmark or vendor spec for at least two of them (e.g., TensorRT YOLOv8l fp16 latency on Jetson Orin NX; Core ML Neural Engine ResNet-50 latency; etc.).
- Written defence must name the rejected alternative and the evidence basis.

## Starter guidance

- Start at block 1 and go left-to-right. Do not start at block 4 (the model) — that is the level-30 reflex.
- For scenarios A / B / C (hardware-attached), chapter 03 is the primary reference. For scenarios D / E / F (hardware-detached), block 1 is the data-ingest pipeline and block 2 is the DICOM / raster / coordinate-system normalisation.
- The right scope for the defence is one block-level trade-off, not a whole-stack story. Examples: "I picked Mask2Former over SAM for block 4 because…", "I picked late fusion over BEV fusion for block 5 because…", "I picked OpenVINO over ONNX Runtime for block 6 because…"
- For the regulated scenarios (A, E), weave the regulatory shape (chapter 06) into block 7's monitoring — what has to be captured, retained, and reported.

## Acceptance criteria

The exercise is complete when:

- Every block is labelled with technology + justification + known limit.
- The latency budget sums to the target and every block's number is defensible.
- The monitoring + retraining loop is drawn as a feedback edge (not an afterthought).
- The written defence (300–500 words) names the rejected alternative, the evidence basis, and the kind of evidence that would change your mind.
- The handoff contract pointer names the downstream consumer and a specific schema (yours or prior art).
- A reviewer with no prior context on your scenario can read the diagram + defence and understand the main technical risk and the main trade-off in ≤ 10 minutes.

## Stretch goals

- Produce a second diagram for the *same scenario* at a different scale (e.g., 1 sensor → 100 sensors; one country → global) and call out which blocks change character and which stay the same.
- Build a quick **latency sanity check** in code. Load any published pretrained detector (YOLO, DETR, Mask2Former) on your laptop and measure the single-image inference time; compare to the block-4 number in your budget. If they disagree by more than 2×, write a paragraph explaining why your target hardware changes the number.
- Draft the **monitoring dashboard mock-up** for block 7 — what charts, which slices, what alarms. One sketch is enough; the point is to make the loop concrete.
