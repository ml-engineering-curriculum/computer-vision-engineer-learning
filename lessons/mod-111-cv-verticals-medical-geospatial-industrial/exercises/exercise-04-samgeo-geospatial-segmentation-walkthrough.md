# exercise-04: SAMGEO Geospatial Segmentation Walkthrough

**Estimated effort:** 3 hours.

## Objective

Stand up a **SAM-based geospatial segmentation pipeline** using [`segment-geospatial` / `samgeo`](https://github.com/opengeos/segment-geospatial) on high-resolution imagery (NAIP, Maxar Open Data, or any high-res basemap), demonstrating **three prompting modes** (box, point, text / LangSAM), tile-batch inference across a non-trivial AOI, and vector output in a documented CRS joined against an external reference layer. The deliverable is a working notebook + a GeoPackage output + a short defended-choice report on which prompting mode you would ship. This exercise exercises chapter 05 and composes with exercise-03 (same CRS / vectorisation discipline).

## Prerequisites

- Chapters 01 + 04 + 05 of this module.
- [`segment-geospatial`](https://github.com/opengeos/segment-geospatial) installed (`pip install segment-geospatial`); pulls in SAM weights on first use.
- A GPU with ≥8 GB VRAM for SAM ViT-H ViT-B works CPU-only but slowly. MobileSAM runs comfortably on CPU.
- Access to a high-resolution imagery source: [NAIP via Planetary Computer](https://planetarycomputer.microsoft.com/dataset/naip) (US only, free, 60 cm), [Maxar Open Data](https://www.maxar.com/open-data) (event-based high-res, free), or any slippy-map basemap you are licensed to use (including [OpenStreetMap](https://www.openstreetmap.org/) aerial tiles via `samgeo.common.tms_to_geotiff`).
- Chapter 05 of [mod-103](../../mod-103-detection-segmentation-tracking-production/) — the SAM / SAM 2 primitives.

## Problem statement

### Part 1 — pick an AOI + a target class

Pick a small AOI (~1 km²) and a target class. Good target-class candidates (reliably work with LangSAM or hand-placed boxes):

- Buildings.
- Swimming pools.
- Solar panels.
- Parking lots.
- Playing fields.
- Roads (requires more work; stretch).
- Ships in harbour (if you have a coastal AOI).

Harder (will likely need fine-tuning, document the attempt):
- Specific crop types.
- Specific vegetation species.
- Vehicles in an urban scene (LangSAM may work for "car"; measure).

Produce `aoi.md` with: bbox, imagery source, pixel resolution, target class, a labelled screenshot showing 5–10 target instances for reference.

### Part 2 — download the AOI as a GeoTIFF

Use `samgeo.common.tms_to_geotiff` (for a basemap source) or a PySTAC query + `rasterio` read (for NAIP / Maxar Open Data) to produce a GeoTIFF of the AOI in the AOI's local UTM CRS.

Save as `aoi.tif` with:
- 3-band RGB (or 4-band with NIR if your source has it; SAM uses only 3 bands but keep provenance).
- Explicit CRS tag.
- Documented pixel resolution.

### Part 3 — run three prompting modes

Produce masks + vector output for the **same target class** using three prompting modes:

**Mode A — box prompts, hand-placed.**

Place 5–10 bboxes around visible targets in the AOI (via a notebook UI, QGIS, or a one-off script). Run `SamGeo.predict(boxes=...)`. Produce `box_hand.gpkg`.

**Mode B — box prompts, detector-driven.**

If your target class has a readily-available detector (e.g. YOLOv8 pretrained on COCO has a "car" class but no "pool"), run it; otherwise, substitute a simpler detector or a per-pixel threshold that reasonably identifies candidate regions (e.g. for pools: blue-channel threshold); use the resulting boxes as SAM prompts. Produce `box_detector.gpkg`.

**Mode C — LangSAM text prompts.**

Run `LangSAM` with your class name as the text prompt, at several `box_threshold` / `text_threshold` values. Produce `langsam.gpkg` at the threshold you would ship.

### Part 4 — tile-batch inference across a larger AOI

Extend your AOI 4× in area (or pick a second AOI of equal size) and run SAM in **tile-batch mode** across the extended area:

- Choose a chip size (typically 1024 or 2048 pixels) + 10–15% overlap.
- Run through your chosen prompting mode (whichever you would ship).
- Merge duplicate masks across chip overlaps in **geographic coordinates** (IoU-NMS in the raster CRS, not pixel space).
- Produce `batch_run.gpkg` + `batch_run.md` documenting runtime + memory + mask count.

### Part 5 — the vector output + external join

The vector output is the deliverable the downstream GIS analyst consumes. In `batch_run.gpkg`:

- Preserve the AOI's CRS.
- Compute `area_m2` per polygon using a projected (metric) CRS.
- Add a `source` attribute recording the prompting mode + model version.
- Simplify the polygons with `shapely.simplify(tolerance=...)` where the tolerance is justified (chapter 05 note: the SAM output is often over-vertex-ed).

Perform at least one **external join**:

- Buildings: join against Microsoft or OSM building footprints for your AOI; report overlap / miss.
- Pools: there may not be an external layer; do a hand-labelled validation on a sample of 20 targets.
- Solar panels: join against public solar-installation datasets where available (e.g. [OpenClimateFix solar PV](https://openclimatefix.org/)).
- Roads: join against OSM roads.

Produce `external_join.md` documenting the comparison + the numbers.

### Part 6 — the eval report

Produce `eval_report.md` with:

- **Per-prompting-mode precision + recall** on a hand-labelled sample (if you have one) or against the external reference (from Part 5).
- **Mask-quality IoU** on at least 10 ground-truth polygons (hand-drawn or from the external reference) per prompting mode.
- **False-positive audit**: pick a sub-region known to have no target instances (e.g., for pools: a forest patch); run your chosen prompting mode; report the false-positive count + visualisation.
- **Per-sub-region slicing**: break the AOI into sub-tiles; report per-tile precision distribution. Where does the model fail?
- **Honest statement of scope**: the eval set is small, not statistically rigorous; the numbers are directional.

### Part 7 — the defended-choice report

Write `choice.md` (half a page):

- Which prompting mode you would ship for a production version of this task + why.
- At least one honest reject: which mode you would **not** ship and why (with a measured number).
- Operator-in-the-loop plan: if your output is wrong 15% of the time, how do you design the UX so the GIS analyst catches the errors rather than being swamped by them?
- A one-sentence note on whether this model is appropriate for an auditable / regulated classification use-case (per chapter 05's final cautions) and why / why not.

## Requirements

1. **AOI document** with bbox + imagery source + target class + reference instances.
2. **AOI GeoTIFF** downloaded reproducibly, CRS-tagged, with documented provenance.
3. **Three prompting-mode outputs** — box-hand, box-detector, LangSAM — as separate GeoPackages.
4. **Tile-batch run** across a 4×-area with geographic-CRS mask-merging + documented runtime.
5. **External join** against a reference layer (or hand-labelled sample if none exists) with precision / recall numbers.
6. **Eval report** with per-mode comparison + per-sub-region slicing + false-positive audit.
7. **Defended-choice page** — ship-choice + honest-reject + operator-loop sketch.
8. **Reproducibility**: SAM checkpoint version, `samgeo` commit, Python dependency pins.

## Starter guidance

- **Pools or buildings first.** Pools are visually distinct and LangSAM reliably picks them up; buildings have the richest external reference layers.
- **Use MobileSAM** if you don't have a GPU — the image encoder is 50× faster and quality is competitive on crisp high-res imagery.
- **LangSAM thresholds matter.** Start with `box_threshold=0.24`, `text_threshold=0.24` and tune. Lower thresholds produce more recall but more false positives.
- **The CRS must be UTM (or local metric)** for the area calculation. Compute `area_m2` after reprojecting to UTM.
- **Tile overlap is non-optional.** 10% is a sensible default; without it objects at chip boundaries are lost.
- **The `tms_to_geotiff` trick** is the fastest path to a working AOI image if you don't want to wrangle PySTAC. Note the licensing on any basemap you use.
- **Operator-loop sketch**: even the best SAM / LangSAM output will have 10–15% error on open-vocabulary tasks. The staff-altitude answer is "ship with a human reviewer", not "tune until perfect."

## Acceptance criteria

A reviewer can:

1. Clone the repo, follow `README.md`, reproduce the AOI download + one prompting mode in <15 minutes.
2. Load any of the three GeoPackages in QGIS (or similar) and see the polygons overlay the AOI image.
3. Read `external_join.md` + `eval_report.md` and understand the per-mode comparison + where the model fails.
4. Read `choice.md` and follow the ship-vs-reject decision.

Self-check: hand `choice.md` to a GIS-literate colleague (or a hypothetical one) and ask: "would you consume this output in your daily workflow?" The answer should be a clear yes/no with a condition.

## Stretch goals

- **Fine-tune SAM's mask decoder** on a small hand-labelled set in your AOI; compare against the pretrained SAM. Fine-tuning instructions are in the [SAM repository](https://github.com/facebookresearch/segment-anything).
- **SAM 2** — replace SAM with SAM 2 and compare.
- **HQ-SAM** for crisp small-object edges — e.g. vehicles.
- **Country-scale run** — expand to a state or small country; adopt distributed processing (Dask or batch inference on a cluster). Report runtime + cost.
- **Compare against a trained segmenter** — train a small UNet on hand-labelled data for your target class and compare precision / recall against SAM. For some classes SAM wins zero-shot; for others a tiny trained model wins by a lot.
- **Add a biometric / privacy audit**: if your AOI is urban + imagery is sub-metre, note any pedestrians or vehicles that would raise GDPR concerns if the output were published. Sketch a mitigation.
- **Hand-review by an adversarial peer** — "find the biggest false-positive region" and the "biggest false-negative region" in your output. Log; tighten.
