# exercise-01: Labelling Platform Choice and Ontology Governance

**Estimated effort:** 2 hours.

## Objective

Produce the two shipping artefacts of a labelling programme: (1) a **labelling-platform decision memo** with your platform pick and the trade-off that drove it, and (2) a **versioned ontology document** that a labelling team could actually calibrate against. The exercise targets the chapter-02 competencies — choosing between Label Studio / CVAT / Scale Nucleus / Roboflow, authoring the ontology, and setting up the inter-rater-agreement loop.

The deliverable is markdown plus a small Label Studio / CVAT labelling config. A reviewer should be able to read the two documents, agree with the platform pick, and start labelling against the ontology without ambiguity.

## Prerequisites

- Chapter 02 of this module (labelling platform and ontology governance).
- [Label Studio](https://labelstud.io/) installed locally (`pip install label-studio` is enough). Alternatively, [CVAT](https://www.cvat.ai/) via the public cloud or docker-compose.
- A folder of 20-100 sample images from any CV task (driving, manufacturing, retail, medical — pick something you have intuition about).

## Problem statement

Choose a CV domain you have some intuition for. Examples: forward-camera vehicle / pedestrian detection; retail-shelf product detection; medical-imaging lesion segmentation; drone-based solar-panel defect detection. The choice drives the ontology complexity; pick a scope that has 5-10 classes and at least two ambiguity sources.

### Part 1 — Platform decision memo (`memo.md`, ≤ 1 page)

Write a one-page decision memo answering:

1. **Context**. The domain, team size, data sensitivity, labelling-volume estimate (orders of magnitude), modality mix (image / video / point cloud / mixed), and the three most important constraints for your situation.
2. **Candidates**. Score Label Studio, CVAT, Scale Nucleus (or another managed-workforce vendor), and Roboflow against:
   - Data residency / self-host requirement.
   - Modality support (image, video, lidar).
   - Workforce (BYO / managed).
   - Workflow / QA features (gold-set injection, consensus, assignment).
   - Price at your estimated volume (public pricing or published benchmarks; ok to use rough estimates).
   - Extensibility (custom labelling UIs, model-in-the-loop integrations).
3. **Pick**. One platform. One paragraph defending the pick. One paragraph on what you give up.
4. **Rejected options**. For each rejected platform, one sentence on why.
5. **Evaluation plan**. If you adopted the pick, what two-week pilot would you run to validate the choice before signing a full contract?

Keep it tight: a reviewer should read it in ≤ 3 minutes.

### Part 2 — Ontology document (`ontology.md`)

Write the full ontology document for your chosen domain, modelled on chapter 02's required contents:

1. **Version header**: `ontology_version: 0.1.0; effective_from: <today>; prior: null; breaking: n/a`.
2. **Hierarchical class list**. At least 5 leaf classes, structured as a tree if natural (`vehicle.four_wheel.car` style).
3. **Per-class definitions**. 2–3 sentences each. Define the class with reference to observable visual features.
4. **Positive examples (≥ 3 per class)**. Attach actual images or clear textual descriptions with file names from your sample folder.
5. **Negative examples (≥ 3 per class)**. Show what *looks like* this class but isn't — especially the common confusions.
6. **Attribute schema**. For each annotation type (bbox, polygon, keypoints), specify the attributes (truncation, occlusion, visibility, orientation, sub-type). Model KITTI's schema if detection; adapt otherwise.
7. **Do-not-label rules**. At least 5 explicit rules. Examples: "reflections in mirrors are not labelled"; "images with resolution < 480p are rejected"; "annotations covering < 10 pixels are skipped".
8. **Edge-case gallery**. At least 5 specific cases where the ontology could be ambiguous, with the adjudicated decision. One image + one-sentence rationale each.
9. **Change-log** section (initially empty).

### Part 3 — Labelling config (`label_config.xml` or equivalent)

Convert the ontology into a working labelling-tool config:

- **If Label Studio** — write a [Labelling Interface XML](https://labelstud.io/tags/) with the class list, attributes, and conditional attributes (e.g., truncation % only shown for bounding boxes).
- **If CVAT** — export a [CVAT label schema JSON](https://docs.cvat.ai/docs/manual/basics/create_an_annotation_task/#labels).
- Launch the tool locally, import 10 of your sample images, label 5 as a smoke test. Screenshot the UI with at least one labelled image.

### Part 4 — Inter-rater agreement plan (`iaa_plan.md`, ½ page)

Write a plan for how IAA will be measured on the first 500-image batch:

- **Size of the double-labelled hold-out** (default: 50 images, 10% of the batch).
- **Metric**: Cohen's κ for class labels, matched-box mean-IoU + unmatched-rate for localisation. Per-class, not just overall.
- **Threshold**: specify the κ / IoU floor at which labelling may proceed to scaled production.
- **Review cadence**: weekly for the first month; monthly afterwards.
- **Remediation protocol**: if a class is below threshold, what happens next? (Ontology update, rater re-training, class retirement.)

## Requirements

1. **`memo.md`** platform pick ≤ 1 page, structured as Part 1.
2. **`ontology.md`** ontology document with all 9 sections from Part 2. Explicit `ontology_version` header.
3. **`label_config.xml`** (or `cvat_labels.json`) — importable into the chosen tool.
4. **At least one screenshot** of the labelling tool with your ontology loaded and one image labelled (`screenshots/smoke_test.png`).
5. **`iaa_plan.md`** half-page Part 4 plan.
6. **A top-level `README.md`** linking all four files.

Everything should live in a single directory (name it anything).

## Starter guidance

- Don't pick a brand-new domain. Pick something you've worked on or have strong intuition for — the ontology quality directly scales with your domain knowledge.
- Keep the class count manageable. 5-10 classes with clear ambiguity sources is more useful than 30 shallow classes.
- For the Label Studio XML, start from a [template on the labelstud.io tags page](https://labelstud.io/tags/) that matches your task shape (`<RectangleLabels>` for detection, `<PolygonLabels>` for segmentation). Modify.
- For edge cases, write down the ones that *actually* confused you during Part 3's smoke test. If labelling 5 images was trivial, your ontology is too shallow.
- The IAA plan can be short. One page total is fine. The purpose is to show you've thought about *measurement*, not to produce a literature review.

## Acceptance criteria

A reviewer can:

1. Read `memo.md` and agree that the platform pick follows from the scored criteria.
2. Read `ontology.md` and produce three correctly-labelled images without asking you follow-up questions.
3. Import `label_config.xml` into the chosen tool and see the expected UI.
4. Read `iaa_plan.md` and know what IAA number would trigger what action.
5. Find the version header and the change-log section. The change-log being empty is fine for v0.1.0.

Self-check: after writing the ontology, pick one of your own edge-case images and ask a friend / colleague unfamiliar with the domain to label it using just your ontology. If they get it wrong or ask a clarifying question, that's a signal to fix the ontology. Document the learning in the change-log and bump the version.

## Stretch goals

- **Add a gold-set injection plan** — specify 20 images from your batch that will be used as hidden gold-standard tasks, and what accuracy threshold on gold triggers an auto-pause of a labeller.
- **Model-in-the-loop pre-labelling** — if your domain allows, wire a pretrained model (YOLOv8 for detection; [SAM / SAM 2](https://segment-anything.com/) for segmentation) into the Label Studio [ML backend](https://labelstud.io/guide/ml.html) and pre-label the smoke-test images. Measure the correction time per image with and without pre-labels.
- **Second platform comparison** — set up the same ontology in a second platform (if you chose Label Studio, also try CVAT, or vice-versa). Write one paragraph on which tool felt stronger for *your* task and why.
- **Compute IAA on real data** — recruit one other person (colleague or friend) to independently label 20 images using your ontology. Compute Cohen's κ (`sklearn.metrics.cohen_kappa_score` for class labels; a small helper for matched-box IoU). Report the numbers and what you learned about your ontology.
- **Datasheet skeleton** — anticipate exercise-06 by starting a Datasheet markdown for this sample dataset. Three sections (Motivation, Composition, Collection process) is enough for v0.
