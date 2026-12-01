# Handoff Contracts to Downstream Teams

## Why this matters

The outputs of the perception stack cross a team boundary every time they flow into a planner, a controller, a product UI, or an infra observability plane. Every crossing is a *contract*: a set of field names, types, frames, timestamps, confidences, and semantics that downstream consumers pin their code to. Change the contract carelessly and you break the stack. Lock it down carefully and you buy months of parallel progress.

A staff-altitude CV Engineer is the author and maintainer of every one of those contracts. This chapter names the four principal consumers of perception output — **autonomy, robotics, product, platform** — and gives a working template for each contract. The chapter is deliberately prescriptive: the point is not to agree on exact field names, it is to never ship a perception interface without pinning those fields down.

## The four downstream consumer classes

| Consumer | What they do with perception output | What the contract must guarantee |
|---|---|---|
| **Autonomy** (path planner, behaviour planner, decision stack) | Compute an action for the next tick | Stable object IDs across frames, bounded latency, predictable failure modes |
| **Robotics** (controller, grasp planner, VIO front-end) | Close a servo loop; plan motions; estimate pose | High-rate ego-motion, metric poses, calibrated confidence |
| **Product** (end-user UI, analytics, moderation, agent tool-use) | Render results, trigger actions, log events | Semantically meaningful classes, timestamped frames, PII-aware redaction |
| **Platform** (model registry, observability, release pipeline, compliance) | Operate the stack and audit it | Model version, dataset version, calibration version, release channel, per-slice metrics |

The contract shape differs per consumer. The authoring responsibility is the same.

## The autonomy / robotics contract: perception messages

Downstream autonomy and robotics stacks read a stream of structured perception messages. The usable schema is close to the one that nuScenes, Waymo Open, and the ROS 2 `vision_msgs` family publish; that is not an accident, it is the result of a decade of consensus-building. A working template:

```protobuf
// PerceptionFrame — one message per sampled tick from the perception stack.
message PerceptionFrame {
  // Identity + versioning.
  string frame_id = 1;            // UUID
  string session_id = 2;          // calibration + model-release channel
  int64  stamp_nanos = 3;         // PTP-synced capture time, scene-stable
  string ego_frame = 4;           // e.g., "base_link" or "ego"
  string model_release = 5;       // semver + git sha of the deployed model
  string calibration_release = 6; // version of the active calibration manifest

  // Detections.
  repeated Detection3D detections_3d = 10;
  repeated Detection2D detections_2d = 11;

  // Segmentation.
  SemanticMap semantic_bev = 20;        // top-down semantic grid, optional
  OccupancyMap occupancy_bev = 21;      // top-down occupancy, optional

  // Ego motion.
  EgoPose ego_pose = 30;                // 6-DoF pose + velocity + covariance

  // Operational signals.
  Health health = 40;                   // per-sensor availability + confidence
}

message Detection3D {
  string track_id = 1;              // stable across frames (tracker-assigned)
  Class  class = 2;                 // fixed enum, co-owned with autonomy
  float  class_confidence = 3;      // calibrated probability
  BBox3D bbox = 4;                  // metric, in ego_frame
  Vector3 velocity = 5;             // m/s, in ego_frame
  Covariance6 covariance = 6;       // pose + velocity uncertainty
  repeated Attribute attributes = 7; // domain extras: is_occluded, is_static ...
}
```

The non-obvious contract clauses — the ones a staff-altitude engineer is expected to argue for in review — are:

- **Stable track IDs.** A detection with `track_id = 42` must remain `track_id = 42` as long as the underlying tracker is confident it is the same object. ID switches silently poison every downstream behaviour model. See `mod-103` for tracker choice (SORT / DeepSORT / ByteTrack / OC-SORT) and the HOTA metric that quantifies this.
- **Calibrated confidences.** A `class_confidence = 0.9` must mean P(class | observation) ≈ 0.9 across the slice distribution. Temperature scaling and isotonic calibration (and per-slice re-calibration) live in `mod-108`.
- **Named ontology.** The `Class` enum is co-owned with autonomy. Adding a class, splitting a class, or relabelling a class is a *coordinated release*, not a perception-team change.
- **Frame semantics.** Every pose, velocity, and bbox includes an explicit frame. Mixing frames is the root cause of a disproportionate number of autonomy bugs. ROS 2's [`tf2`](https://docs.ros.org/en/rolling/Concepts/About-Tf2.html) and Apollo / Autoware / Waymo's internal frame graphs are the reference prior art.
- **Covariance, not just a point estimate.** Downstream Kalman / factor-graph fusion needs uncertainty; publishing a point estimate without covariance forces consumers to invent one.
- **Health channel.** A sensor dropout, a thermal-throttle event, a calibration-monitor alarm — all show up in a single `Health` substructure so the planner can degrade gracefully instead of trusting stale data.
- **Scene-stable timestamps.** `stamp_nanos` is the time the *scene was sampled* (shutter time), not the time the perception result was emitted. Latency budgets are the gap between the two.
- **Versioning.** `model_release` and `calibration_release` let the consumer disambiguate behaviours across releases during canary rollouts.

Existing dataset schemas to study for prior art: [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit), [Waymo Open Dataset](https://github.com/waymo-research/waymo-open-dataset), [Argoverse 2](https://www.argoverse.org/av2.html), [ROS 2 `vision_msgs`](https://github.com/ros-perception/vision_msgs), [Apollo Perception interfaces](https://github.com/ApolloAuto/apollo).

## The product contract: application-facing perception

Product consumers (end-user UIs, analytics, moderation, agentic tool-use that calls perception via an API) care about different things. A working template:

```yaml
# perception.result.v1 — the JSON (or protobuf) a product service returns.
result:
  request_id: "req_01HFV…"
  model_release: "yolov8l-bev-2026Q3.2"
  dataset_release: "retail-shoppers-2026Q3"
  latency_ms: 42
  detections:
    - id: "det_01"
      class: "shopper"                      # human-readable, not enum ordinal
      class_confidence: 0.91
      bbox_xyxy: [120, 340, 260, 720]        # pixel coordinates
      embedding_id: "emb_01HFV…"             # opaque handle, not the vector
      pii_redaction:                         # mandatory substructure
        face_redacted: true
        plate_redacted: false                # not applicable in this scene
  warnings: []
  errors: []
```

The staff-altitude clauses here:

- **Human-readable class strings, not ordinals.** Product teams read `"shopper"`; downstream analytics pivots on strings; nobody but the perception team has an opinion on class ordinals.
- **Model + dataset release, always.** Every result is traceable to a specific training artefact.
- **Pixel coordinates in the image frame, with the image size accessible.** Product UIs render pixels. Do not make them do 3D frame math.
- **Opaque handles, never raw embeddings.** Returning a raw embedding vector to an external client leaks training-distribution information and enables model-extraction attacks. See `ai-infra-security` (L35) for depth.
- **Explicit PII substructure.** Face / plate / sensitive-text redaction happens at the edge of the perception service, and the contract advertises what was redacted so downstream logs can be trusted.
- **Warnings vs errors.** Warnings degrade silently; errors are consumed as alarms. The split is explicit, not implicit in a status code.

Reference prior art: [Google Cloud Vision API](https://cloud.google.com/vision/docs), [AWS Rekognition](https://docs.aws.amazon.com/rekognition/), [Azure Vision](https://learn.microsoft.com/azure/ai-services/computer-vision/). Study their response schemas even if you never call them — they encode years of product-facing contract design.

## The platform contract: observability and audit

The platform team (ML platform, MLOps, SRE, compliance) needs to operate and audit the stack. The contract here is a set of signals the perception service emits for every release and every request:

- **Per-request** — latency (p50 / p95 / p99), model release, calibration release, device identity for edge requests, inference backend (TensorRT engine version, ONNX Runtime EP, OpenVINO version, Core ML compute units).
- **Per-release** — model card + dataset card (schema from Mitchell et al. 2019 Model Cards + Gebru et al. 2018 Datasheets for Datasets), export artefact SHAs, per-slice eval table (mAP / IoU / HOTA / fairness slices with bootstrap CIs), corruption + adversarial deltas.
- **Per-slice** (for regulated verticals) — demographic-slice performance (NIST FRVT-style reporting for face / biometrics; `mod-108` for eval, `mod-111` for vertical reporting), geographic-slice performance (region, weather, time-of-day), downstream-task-slice performance (per-class, per-use-case).
- **Per-incident** — on an incident the platform team pulls model release, calibration release, dataset version, canary status, and the last three releases' per-slice tables for diff. Making those pullable in one query is a perception-team design cost.

Tools that make this easier: [Weights & Biases](https://docs.wandb.ai/) and [MLflow](https://mlflow.org/docs/latest/index.html) for experiment / model tracking; [DVC](https://dvc.org/doc) and [FiftyOne](https://docs.voxel51.com/) for dataset versioning and per-sample slice inspection; [Arize Phoenix](https://docs.arize.com/phoenix) / [Fiddler](https://www.fiddler.ai/docs) / [Evidently](https://docs.evidentlyai.com/) for drift + fairness observability.

## Contract change management

Every contract eventually changes. The staff-altitude practice:

- **Versioned schemas.** Each contract has a `v{N}` tag. Changes bump the version; downstream consumers pin to a version range.
- **Deprecation windows.** A removed field is marked deprecated for at least one release cycle before removal, with a migration guide published.
- **Canary rollouts of schema changes.** The new schema ships to a small slice of consumers; metrics compared; then promoted.
- **Co-signed changes with the primary consumer team.** Autonomy changes to the `Class` enum co-signed by the autonomy lead. Product changes to PII substructure co-signed by the product + legal leads.

This is where the role genuinely leads. The *technical content* of the schema change is a senior-ML-engineer decision. The *coordination of its rollout across teams* is the staff-altitude call.

## Example: a handoff memo for a new perception consumer

> Subject: Perception → Robot-Grasp Planner v2 contract (draft)
>
> **Consumer:** Grasp-planner team (robotics group).
> **Schema version proposed:** `PerceptionFrame v2.1`, new `GraspCandidate` substructure under `Detection3D.attributes`.
> **Scope of change:**
> - Adds `GraspCandidate.approach_vector`, `GraspCandidate.width_m`, `GraspCandidate.confidence` on objects classified as graspable.
> - Does not change existing fields; backward-compatible with v2.0.
> **Model release:** `grasp-detector-2026Q4.1` ships alongside, gated behind the `GRASP_V2_1_ENABLED` feature flag on the planner side.
> **Rollout plan:** 1% canary to lab robots; graduate to 25% / 100% over two weeks; v2.0 schema deprecated two quarters after v2.1 reaches 100%.
> **Named owners:** CV Engineer (me), Grasp-Planner Tech Lead (NN), Robotics Platform SRE (NN).
> **Open questions:** should `width_m` include a covariance channel? Grasp planner currently assumes 5 mm fixed uncertainty — flagged for pre-launch review.

Exercise 01 asks you to write a role-scope memo; exercise 02 asks you to draw the stack; the contract memo above is the sort of artefact that sits downstream of both and that the role is expected to produce habitually.

## Summary

- The perception stack crosses a team boundary every time it emits output. Those crossings are contracts.
- Four principal consumer classes — autonomy, robotics, product, platform — each want a different shape of contract. All need versioning, named ownership, and change-management discipline.
- The autonomy/robotics contract is structured perception messages: stable track IDs, calibrated confidences, named ontologies, explicit frames, covariance, health signals, scene-stable timestamps, versioning.
- The product contract is human-readable, release-tagged, PII-aware, pixel-framed.
- The platform contract is per-request telemetry + per-release model and dataset cards + per-slice evaluation + per-incident pullability.
- Staff-altitude authorship is not inventing one contract and shipping it — it is naming every contract, versioning it, co-signing changes with consumers, and keeping the whole surface narrow enough to maintain.
