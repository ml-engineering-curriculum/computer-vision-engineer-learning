# exercise-06: ByteTrack and OC-SORT Multi-Object Tracking

**Estimated effort:** 3 hours.

## Objective

Run **ByteTrack** and **OC-SORT** on the same detector output over the same video and produce a side-by-side MOT comparison. Publish HOTA / MOTA / IDF1 numbers, latency per frame, and a one-page recommendation naming which tracker you would ship for the chosen scenario. The goal is to build hands-on muscle with the two dominant SORT-family trackers and to practice the modern MOT metric protocol.

## Prerequisites

- Chapter 05 (multi-object tracking) of this module.
- Chapter 08 (evaluation and the HOTA metric).
- A detector you can run per-frame — YOLOv11 is easiest; any detector that can emit `(cls, bbox, score)` per frame is fine.
- `pip install ultralytics trackeval supervision opencv-python`.
- One of the following datasets with ground-truth MOT annotations:
    - [MOT17](https://motchallenge.net/data/MOT17/) — the standard pedestrian benchmark; download requires account; use the training split for a reproducible eval.
    - [MOT20](https://motchallenge.net/data/MOT20/) — high-density pedestrian.
    - [DanceTrack](https://github.com/DanceTrack/DanceTrack) — the non-linear-motion stress case; easier to download.
    - [BDD100K MOT split](https://bdd-data.berkeley.edu/) — driving-scene MOT.
    - An in-domain video clip with hand-authored `gt.txt` in the MOT17 format (frame, track_id, x, y, w, h, score, cls, visibility). For short in-house clips, hand-labelling 2-3 minutes of video is practical; use the SAM 2 tool from exercise 05 to speed it up.
- [`TrackEval`](https://github.com/JonathonLuiten/TrackEval) — the canonical HOTA / MOTA / IDF1 evaluator.

## Problem statement

1. Pick one dataset above. Fix the detector (YOLOv11-m with a public COCO-pretrained checkpoint is the default; swap in a domain-tuned detector if available).
2. Produce detections per frame, save them in the MOT17 `det.txt` format (`frame, -1, x, y, w, h, conf, -1, -1, -1`). This is the detector output both trackers will consume.
3. Run **ByteTrack** and **OC-SORT** on those detections. Use the reference codebases ([`ifzhang/ByteTrack`](https://github.com/ifzhang/ByteTrack), [`noahcao/OC_SORT`](https://github.com/noahcao/OC_SORT)) — or the Ultralytics built-in `bytetrack.yaml`, or MMTracking's configs — but use the *same* detector output for both runs. The point is to isolate the tracker.
4. Evaluate both with `TrackEval` using the HOTA metric suite.
5. Produce a one-page comparison report.

## Requirements

1. **Shared detector output.** The two trackers must see byte-identical input. Save `det.txt` per sequence under `artefacts/dets/<seq>/det.txt`; both tracker runs read from there.
2. **Trackers at default hyperparameters first.** Run both at the reference defaults before any tuning. Report those numbers as the baselines.
3. **Then one principled tuning pass per tracker.** For ByteTrack, the two knobs that matter most are the high-confidence and low-confidence thresholds (`track_thresh`, `det_thresh`). For OC-SORT, the key knobs are `delta_t` (observation-centric momentum window) and `max_age`. Run a small grid (~3-4 settings each) and pick the best by HOTA.
4. **Evaluation with `TrackEval`.** Publish `HOTA / DetA / AssA / MOTA / IDF1 / IDs (switches) / FP / FN / MT / ML`. Not just one number.
5. **Per-sequence breakdown.** Aggregate numbers hide per-sequence failure. Publish a per-sequence table with HOTA for each tracker on each sequence.
6. **Latency.** Measure ms per frame for each tracker on a fixed clip (10 s is enough). Separate detector latency from tracker latency; the comparison is on the tracker alone.
7. **One-page report.** A recommendation — which tracker, which tuned settings, on what surface and what scenario, with one paragraph each on (a) data ask, (b) failure modes, (c) what would make you reconsider.

## Starter guidance

- **Precompute detections once.** Running a YOLO detector on MOT17-train takes ~5 min on one GPU; cache the output. Re-running the detector on every tracker experiment is wasted time.
- **Confidence thresholds matter.** ByteTrack's thesis is "keep the low-confidence detections and use them in a second matching step." Default `track_thresh=0.6, det_thresh=0.1` is a good starting point; lower `det_thresh` on crowded scenes.
- **Scale normalisation.** Different datasets use different image sizes; some trackers assume pixel coordinates and some assume normalised. Double-check the `det.txt` units before you compare numbers.
- **OC-SORT's momentum window (`delta_t`) is the most impactful knob** on non-linear motion. On DanceTrack, bump it from the default 3 to 5-8 and watch AssA climb.
- **HOTA is the primary metric.** Chapter 05 and chapter 08 both say so. MOTA is historical; publish both.
- **The TrackEval CLI is fiddly.** Prefer the Python API: `trackeval.Evaluator` + `trackeval.datasets.MotChallenge2DBox`. Expect to spend an hour on the eval wiring; budget for it.
- **Ultralytics shortcut.** `model.track(source=..., tracker="bytetrack.yaml", persist=True)` runs end-to-end ByteTrack in one line; equivalent `botsort.yaml` for BoT-SORT. Use these for a sanity check before running the reference codebases.

## Acceptance criteria

The exercise is complete when:

- Both trackers ran on identical detector output; default and tuned numbers are published.
- Per-sequence HOTA / DetA / AssA / MOTA / IDF1 / ID switches are in the report.
- Latency per frame is measured on the same hardware for both trackers.
- The one-page recommendation is specific — the chosen tracker, the tuned hyperparameters, the scenario surface, and the data ask.
- `./reproduce.sh` (or equivalent) re-runs detector → tracker → eval end-to-end.

## Stretch goals

- **Add BoT-SORT / StrongSORT.** Drop in [BoT-SORT](https://github.com/NirAharon/BoT-SORT) or Ultralytics' `botsort.yaml` with a Re-ID embedding; measure the IDs-vs-latency trade-off. Chapter 05's "add appearance when ID stability matters" question becomes measured.
- **Swap the detector.** Repeat the experiment with a two-stage detector (Cascade R-CNN) on the same clips; observe how tracker rankings change with detector characteristics.
- **An end-to-end tracker for contrast.** Run [MOTRv2](https://github.com/megvii-research/MOTRv2) on the same sequences; compare on HOTA. Chapter 05's "end-to-end is not shipping yet" claim is testable.
- **A line-crossing counter product.** Using [Supervision](https://github.com/roboflow/supervision)'s `ByteTrack + LineZone` utilities, build a people-counter on a 1 minute clip. The one real product this exercise is a prototype of.
- **Cross-camera Re-ID stretch.** On a short clip with two cameras of the same space (if you can record one), measure how badly ByteTrack / OC-SORT handle re-identification across cameras. The answer is "badly" — the stretch is to add a Re-ID stage from TorchReID / FastReID and measure the delta.
- **Evaluate under distribution shift.** Run both trackers on an out-of-distribution clip (different weather, different camera angle, different crowd density) and report the delta. Previews mod-108.
