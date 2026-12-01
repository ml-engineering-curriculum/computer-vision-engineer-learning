# exercise-03: Geospatial Change-Detection Recipe

**Estimated effort:** 4 hours.

## Objective

Stand up a **bi-temporal change-detection pipeline** on a Sentinel-2 (or Landsat 8/9) region of your choice, with the full STAC → median composite → co-register → tile-inference → vectorise chain traced end-to-end, and defend one chapter-04 design choice with measured numbers. The deliverable is a working pipeline + a change map + a short defended-choice report, not a leaderboard model. The exercise exercises chapter 04 and sets up exercise-04's SAM-based geospatial segmentation twist.

## Prerequisites

- Chapters 01 + 04 of this module.
- A Microsoft Planetary Computer account (free) or AWS CLI access to the Open Data buckets, and the Python geospatial stack: [`pystac-client`](https://pystac-client.readthedocs.io/), [`stackstac`](https://stackstac.readthedocs.io/), [`rasterio`](https://rasterio.readthedocs.io/), [`rioxarray`](https://corteva.github.io/rioxarray/), [`xarray`](https://xarray.dev/), [`shapely`](https://shapely.readthedocs.io/), [`geopandas`](https://geopandas.org/), [`AROSICS`](https://github.com/GFZ/arosics) (for co-registration).
- Chapter 04 of [mod-108](../../mod-108-cv-evaluation-robustness-and-safety/) — the uncertainty + slicing discipline the final report sits inside.
- Optional: [TorchGeo](https://torchgeo.readthedocs.io/) for a pretrained encoder, or a ChangeFormer / BIT / SNUNet-CD implementation; a GPU helps but is not strictly required if the ROI is small.

## Problem statement

### Part 1 — pick a use case + define the ROI

Pick one change-detection use case:

- **Deforestation** — e.g., a 10×10 km tile in the Brazilian Amazon, Indonesia, or the Congo Basin, 2022 vs 2024.
- **Flood extent** — one event with well-documented pre + post dates (e.g., Pakistan 2022 floods, Libya Derna 2023).
- **Urban expansion** — a growing city's periphery, 5-year or 10-year.
- **Burn scar** — a well-documented wildfire season (California 2020, Greece 2023, Chile 2024).
- **Agricultural change** — a known crop-rotation / land-conversion area.

Produce `roi.md` with:

- A bbox (lat/lon) and a map screenshot of the ROI.
- The before + after date windows (a month each is typical for Sentinel-2 median compositing).
- The use case + the specific "change" you are looking for.
- Any published ground-truth or expert reference (news article, publication, authoritative dataset like [Global Forest Watch](https://www.globalforestwatch.org/) or [Copernicus Emergency Management Service](https://emergency.copernicus.eu/)).

### Part 2 — the STAC + median-composite pipeline

Author a reproducible script that:

1. Queries the [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) STAC catalogue for Sentinel-2 L2A over your ROI + before-window + cloud filter.
2. Loads the chosen bands at 10 m via `stackstac.stack` (at minimum B02 / B03 / B04 / B08; add B11 / B12 if your use case is burn-scar or vegetation-stress).
3. Produces a **median composite** over the before-window to suppress cloud + sensor-level noise.
4. Repeats for the after-window.
5. Writes both composites as **Cloud-Optimised GeoTIFFs** in the ROI's UTM CRS (not EPSG:4326) with explicit tags for provenance.

Produce `pipeline.md` with:

- Number of scenes queried per window + cloud-cover distribution.
- The CRS choice + justification.
- The median-composite visualisation (RGB composite image) for both dates.

### Part 3 — the co-registration audit

Run [`AROSICS`](https://github.com/GFZ/arosics) (or implement a simple phase-correlation co-registration) between the two composites. Report:

- RMSE displacement **before** co-registration (expected: 0–1 pixel for L2A of the same relative orbit; worse across orbit or across cloud-masked composites).
- RMSE displacement **after** co-registration.
- The applied offset.
- Overlay screenshots of a stable reference feature (a road intersection, a building corner) before and after.

If the before-correction RMSE is already <0.5 pixel, document it and move on; the check is the deliverable, not a forced correction.

### Part 4 — the change-detection model

Pick one of:

- **A classical baseline** — NDVI difference (for deforestation / agricultural), NBR difference (for burn scars), NDWI difference (for flood extent); threshold at a defended value.
- **A pretrained open model** — e.g. the [`torchgeo.models.ChangeStar`](https://torchgeo.readthedocs.io/en/stable/api/models.html#torchgeo.models.changestar_farseg_resnet50) or a [ChangeFormer](https://github.com/wgcban/ChangeFormer) implementation with LEVIR-CD weights; be honest that the domain mismatch is real (the model was trained on building change; adapting it to vegetation change may need fine-tuning).
- **A bi-temporal model you fine-tune** on [OSCD](https://rcdaudt.github.io/oscd/) or [S2Looking](https://github.com/S2Looking/Dataset) and apply to your ROI (stretch).

Produce a **change probability raster** over the ROI + a vectorised polygon layer at a defended threshold.

### Part 5 — the known-failure-mode audit

Pre-register the failure modes relevant to your use case (phenology, sun angle, cloud shadow, co-registration slop, seasonal agriculture, water-level change) from chapter 04. For each, produce evidence:

- Either a visualisation showing the failure mode occurring in your pipeline, or
- A mitigation step you applied + a visualisation showing the mitigation working.

Produce `failure_modes.md`.

### Part 6 — the eval report

For your use case, you likely do not have per-pixel ground truth. Evaluate at the resolution the ground truth supports:

- **Confirmatory analysis** against an external authoritative layer: compare your detected deforestation polygons against Global Forest Watch's PRODES / Hansen / UMD GFW-GLAD alerts for your ROI; or compare your flood extent against the Copernicus EMS activation for the event; or similar.
- **Hand-labelled sample**: label 20–50 random tiles yourself (or with a colleague) as "change" / "no change"; compare predictions. Report per-class precision + recall + bootstrap 95% CIs.
- **Per-sub-region slicing**: break your ROI into sub-tiles and report the per-sub-tile precision / recall distribution; surface sub-regions where the model fails.
- **Area reporting**: hectares of detected change in your ROI, with CI.

Produce `eval_report.md` with these sections + an **honest discussion of what the eval cannot answer** (e.g., "we cannot measure false-negative rate without exhaustive labelling; the true rate is unknown").

### Part 7 — the defended-choice page

Pick one design choice you felt most pressure on — the band selection, the composite window length, the co-registration decision to apply or skip, the choice of classical vs pretrained model, the threshold, the use of auxiliary land-cover mask. Write a **one-page defence**: alternative considered, measured numbers per side, decision.

## Requirements

1. **ROI document** with bbox + dates + use case + reference ground truth.
2. **Reproducible STAC + composite pipeline** with provenance tags on the output COGs.
3. **Co-registration audit** with before/after RMSE + visual overlay.
4. **Change-detection model output** as a change probability raster + a vectorised polygon layer in the ROI's CRS.
5. **Known-failure-mode audit** with evidence per failure mode.
6. **Eval report** comparing against an authoritative external layer **and** a hand-labelled sample, with per-sub-region slicing + area + CIs.
7. **Defended-choice page**.
8. **Reproducibility**: configs + commit SHA + Python dependency pins + exact STAC query parameters.

## Starter guidance

- **Sentinel-2 L2A** is almost always the right starting choice: free, global, 10 m, 5-day revisit, atmospherically corrected.
- **Microsoft Planetary Computer** is the fastest way in; it has free compute via a Hub launcher if you don't have a local setup.
- **Pick a small ROI first**. A 10×10 km tile is enough to see the pipeline end-to-end. Scaling up is the stretch goal.
- **Median composite over at least two weeks** of Sentinel-2 acquisitions per date-window to kill residual cloud. For high-cloud regions (equator, monsoon season) you may need a longer window or a cloud-free scene search.
- **CRS: switch to UTM early**. Area arithmetic in EPSG:4326 is wrong.
- **Phenology trap**: if your use case is deforestation, match months (July-2022 vs July-2024), not calendar quarters.
- **Ground truth will be imperfect**. GFW-GLAD alerts have known omissions; Copernicus EMS flood extents have known boundary uncertainty. Report the comparison; don't claim equivalence to truth.
- **Hand-labelled sample size**: 20–50 tiles is plenty for CI-wide-but-interpretable precision / recall. Do not spend 3 hours labelling 500 tiles for an exercise.
- **Honesty about the model choice**: a pretrained LEVIR-CD ChangeFormer applied to Amazon deforestation is domain-mismatched. Report that mismatch; mitigate with a classical baseline or fine-tune (stretch).

## Acceptance criteria

A reviewer can:

1. Clone the repo, follow `README.md`, reproduce the STAC query + composite in <20 minutes with a Planetary-Computer account.
2. Open the co-registration audit and confirm the pipeline checks for mis-registration.
3. Load the change polygon layer in QGIS (or any GIS) and see it overlay the ROI.
4. Read `failure_modes.md` and understand which failure modes were pre-registered + which mitigations were applied.
5. Read `eval_report.md` and understand what the eval does and does not claim.
6. Read the defended-choice page and follow the argument + the numbers.

Self-check: hand the eval report to a colleague who has never seen remote sensing and ask: "does this model work?" The colleague should come back with a nuanced "works for X at a Y precision / recall with these known blind spots" — if they come back with "yes" or "no" alone, the report hasn't communicated its honest scope.

## Stretch goals

- **Multi-temporal (3+ dates)** change detection — add a third date; produce a time-series change-probability map.
- **Fine-tune a change-detection model** on OSCD or S2Looking + evaluate on your ROI; compare against the pretrained baseline.
- **Add a Sentinel-1 SAR arm** — for a flood use case especially, SAR penetrates cloud; compare the SAR-derived flood extent against the optical.
- **Country-scale run** — expand the ROI to a large region; adopt tiled processing with [`dask`](https://www.dask.org/) + Planetary Computer compute.
- **Produce a web-mappable output** — tile the result as [MBTiles / PMTiles](https://docs.protomaps.com/pmtiles/) and serve as a slippy-map overlay.
- **Hand-review by an adversarial peer** — "find the most dishonest claim in the eval report." Log; tighten.
- **Cross-reference against an authoritative national layer** where applicable (e.g. IBGE PRODES for Brazil deforestation).
