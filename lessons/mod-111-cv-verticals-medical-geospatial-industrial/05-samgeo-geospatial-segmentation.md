# SAM-Based Geospatial Segmentation — SAMGEO Patterns

## Why this matters

[SAM](https://segment-anything.com/) ([Kirillov et al., ICCV 2023, arXiv:2304.02643](https://arxiv.org/abs/2304.02643)) and [SAM 2](https://ai.meta.com/sam2/) ([Ravi et al., 2024, arXiv:2408.00714](https://arxiv.org/abs/2408.00714)) changed the segmentation default — a prompt-based generalist model that produces object-level masks from box, point, text, or grid prompts, with no task-specific training. [Mod-103 chapter 05](../mod-103-detection-segmentation-tracking-production/) walks the SAM API at generic depth. This chapter walks what changes when the input is a georeferenced raster tile, the output must be a vector polygon in a documented CRS, and the imagery is sometimes multispectral, sometimes gigapixel-scale, and almost never at ImageNet statistics.

The practical shape is a wrapper library: [`segment-geospatial`](https://github.com/opengeos/segment-geospatial) (shipped as `samgeo` in Python) by Qiusheng Wu, which integrates with [geemap](https://geemap.org/) and the broader open geospatial-Python stack to:

1. **Read raster tiles** (local GeoTIFF or COG) at arbitrary resolution.
2. **Tile them** into SAM-digestible patches with controlled overlap.
3. **Run SAM / SAM 2 / Mobile-SAM / HQ-SAM / MedSAM / etc.** across the tiles.
4. **Vectorise the resulting masks** into polygons in the raster's CRS.
5. **Expose text / box / point prompts** (via Grounding DINO + SAM composition for text), batch-processable at mosaic scale.

SAMGEO is to geospatial SAM what MONAI is to medical PyTorch — the ecosystem-glue library that captures the vertical's I/O + geometry conventions so the modelling engineer doesn't re-derive them.

## The gap SAMGEO closes

Plain SAM out of the box is **almost right** on satellite imagery but breaks on three predictable things:

1. **Georeferencing**. SAM returns masks in pixel coordinates. For the output to be usable downstream — overlaid on a map, joined against cadastral boundaries, measured in hectares — the mask must carry the raster's CRS + affine transform. SAMGEO carries the metadata through and re-projects the output.
2. **Tile-batch inference over mosaics**. A single Sentinel-2 tile is 10980×10980 pixels; a mosaic is much larger. SAM cannot ingest this as one forward pass. SAMGEO manages the sliding-window inference, the seam handling (overlapping windows + mask-merging), and the memory.
3. **Image statistics**. SAM's image encoder was trained on natural-photograph statistics. A 13-band Sentinel-2 image at raw reflectance is not that; a true-colour (B04 / B03 / B02) composite re-scaled to `[0, 255]` is close enough to work. SAMGEO defaults to a 3-band pre-processing step before SAM; the ML engineer picks which three (true colour, false-colour infrared, or a task-tuned band combination).

In the regulated / production context, SAMGEO is a **productivity multiplier for one-shot or prompt-driven tasks** (an analyst needs the footprints of every building in a bbox; an insurance adjuster needs flood-extent polygons after a specific event); it is **not** a fine-tuned domain segmenter for large-scale deployment, which would still be nnU-Net-shaped or a domain-fine-tuned backbone.

## The SAMGEO primitives

The core objects:

- **`SamGeo`** — the generic wrapper. Takes a SAM checkpoint path or Hugging Face ID, a model type (`vit_h`, `vit_l`, `vit_b`, `vit_sam2_*`), optional device override. Methods:
  - `.set_image(source)` — load a GeoTIFF / COG / numpy array.
  - `.generate(output, batch=True, foreground=True, erosion_kernel=(3, 3), mask_multiplier=255)` — automatic-mask generation over a tile grid.
  - `.predict(bboxes=..., point_coords=..., point_labels=..., output=...)` — prompt-based inference.
  - `.tiff_to_vector(tiff, vector)` — rasterise to vector output.
- **`LangSAM`** — Grounding DINO + SAM composition, enabling **text-prompted** segmentation ("buildings", "swimming pools", "solar panels", "wetlands"). Text prompts are powerful but brittle — the usable prompt vocabulary is the Grounding DINO training distribution's vocabulary.
- **`SamGeo2`** — SAM 2 variant with video / time-series support for change-over-time tasks.
- **`SamGeo2Video`** — temporal mask propagation across a stack of co-registered dates.

A representative script for a prompt-driven building-footprint extraction:

```python
from samgeo import SamGeo
from samgeo.common import tms_to_geotiff

# 1. Download a raster for a bbox (NAIP 60cm or ESRI aerial basemap)
bbox = [-82.35, 29.12, -82.33, 29.14]
tms_to_geotiff(output="tile.tif", bbox=bbox, zoom=20, source="Satellite")

# 2. Initialise SAM
sam = SamGeo(
    model_type="vit_h",
    checkpoint="sam_vit_h_4b8939.pth",
    automatic=False,  # we will use box prompts
    sam_kwargs=None,
)

# 3. Load image
sam.set_image("tile.tif")

# 4. Prompt with a bbox around each candidate building (from a detector or by hand)
boxes = [[x1, y1, x2, y2], ...]  # image-space pixel coordinates
sam.predict(boxes=boxes, output="masks.tif", dtype="uint8")

# 5. Vectorise to GeoPackage in input CRS
sam.tiff_to_vector("masks.tif", "buildings.gpkg", simplify_tolerance=0.3)
```

For text prompts (LangSAM):

```python
from samgeo.text_sam import LangSAM
sam = LangSAM(model_type="vit_h")
sam.predict("tile.tif", "swimming pool", box_threshold=0.24, text_threshold=0.24, output="pools.tif")
sam.tiff_to_vector("pools.tif", "pools.gpkg", simplify_tolerance=0.2)
```

For automatic segmentation across a mosaic (unpromoted — every object SAM finds):

```python
sam = SamGeo(model_type="vit_h", automatic=True, sam_kwargs={"points_per_side": 32})
sam.generate("mosaic.tif", output="auto_masks.tif", batch=True, foreground=True)
sam.tiff_to_vector("auto_masks.tif", "all_objects.gpkg")
```

## Prompt strategies by task

The choice of prompting mode is the central design decision when using SAM-family models for a geospatial task.

### Box prompts

The strongest prompting signal. SAM's mask quality is best when conditioned on a tight bbox around the target. The upstream problem becomes "where do the boxes come from":

- **A dedicated detector**: train a lightweight YOLO / DETR on a labelled dataset, use its boxes as SAM prompts. This is the standard pipeline for building / vehicle / ship detection — the detector picks targets, SAM refines the mask.
- **Analyst-placed boxes**: for one-shot analyst work, a human draws a bbox and SAM produces the polygon.
- **Grid of boxes**: for fully unsupervised extraction of foreground objects across a scene.

Staff-altitude practice: for a production pipeline producing segmentation output at scale, box-prompting with a trained detector is the typical architecture; SAM is "the segmentation head" and the detector is "the recall layer."

### Point prompts

A single positive point + optional negative points. Useful when a bbox is not natural (irregular, arbitrary shape). Prompts can be gridded (SAM's `automatic=True` mode is a dense point grid) or targeted (one point per target of interest).

### Text prompts via LangSAM

LangSAM uses [Grounding DINO](https://arxiv.org/abs/2303.05499) to generate boxes from a text query and SAM to refine them to masks. This is the **unlock for ad-hoc analyst workflows** ("show me every solar array in this county"). Caveats:

- **Vocabulary is the Grounding DINO training distribution**. Specialist / technical terms (specific crop species, particular geological features) may not work; test first.
- **False positives are frequent**. "Building" will also catch sheds and awnings; threshold the Grounding DINO box confidence aggressively.
- **Not for regulatory evidence**. Text-prompted output is good for exploration, triage, and analyst enrichment; it is **not auditable** as the sole classification for a regulated workflow. If the evidence package needs class-wise accuracy, a trained classifier upstream is needed.

### Mask prompts

SAM supports a prior mask as a prompt — useful for iterative refinement ("I have a rough prediction from a classical method; refine the edges"). Rarely the primary mode in a geospatial production pipeline.

## Variants worth knowing

| Model | Checkpoint size | Strength | Primary use |
|---|---|---|---|
| **[SAM ViT-H](https://github.com/facebookresearch/segment-anything)** | 2.5 GB | Best mask quality on photographic | Default when GPU memory + latency allow |
| **SAM ViT-L / ViT-B** | ~1.2 GB / ~360 MB | Mid-tier accuracy / speed | When ViT-H is too slow |
| **[MobileSAM](https://github.com/ChaoningZhang/MobileSAM)** | 39 MB | 50× faster image encoder | On-CPU / edge; analyst notebook responsiveness |
| **[FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM)** | YOLOv8-seg backbone | Fully-convolutional alternative | Where SAM's transformer is too heavy |
| **[HQ-SAM](https://github.com/SysCV/sam-hq)** | SAM + mask-decoder tweak | Finer mask edges on small objects | When edge precision matters |
| **[SAM 2](https://github.com/facebookresearch/sam2)** | multiple | Memory for video + time | Change-over-time / multi-date |
| **[MedSAM](https://github.com/bowang-lab/MedSAM)** | SAM + medical fine-tune | Medical-imaging domain shift | Chapter 02, not this chapter |
| **[LangSAM](https://github.com/luca-medeiros/lang-segment-anything)** | GDINO + SAM | Text prompting | Ad-hoc analyst exploration |

For geospatial production work the useful subset is **{SAM ViT-H or SAM 2, MobileSAM, HQ-SAM, LangSAM}**. MobileSAM for notebook responsiveness, SAM ViT-H / SAM 2 for mask quality on an overnight batch, HQ-SAM when small-object edges matter (vehicle / vessel detection), LangSAM for exploratory prompts.

### Fine-tuning SAM for geospatial domains

Pretrained SAM's image encoder has limited exposure to overhead-view imagery. For a long-running production use-case, SAM can be fine-tuned on a domain-specific dataset:

- **Fine-tune the mask decoder only** (cheap; freezes the image encoder).
- **Fine-tune the image encoder with LoRA** (mid-cost; adapts the representation).
- **Full fine-tune** (expensive; only when there is budget and data for it).

Known fine-tunes: [RSPrompter](https://arxiv.org/abs/2306.16269) (automatic prompting for remote sensing), [SAM-Road](https://arxiv.org/abs/2401.02317) (road extraction), [SAM4UAV](https://github.com/kielingbr/SAM4UAV). Staff practice: start with pre-trained SAM; fine-tune only when a measured pre-trained-SAM baseline fails on the task.

## Tile-batch inference over a mosaic

The mechanical shape of a production SAMGEO job:

```python
from samgeo import SamGeo
import rasterio

with rasterio.open("mosaic.tif") as src:
    W, H = src.width, src.height
    tile = 1024
    overlap = 128

sam = SamGeo(model_type="vit_h", automatic=False)

all_masks = []
for y in range(0, H, tile - overlap):
    for x in range(0, W, tile - overlap):
        chip = read_window("mosaic.tif", x, y, tile)
        sam.set_image(chip)
        masks = sam.generate(output=None)  # list of per-mask dicts with xy segmentation
        all_masks.extend(georeference(masks, src, x, y))

merged = merge_overlapping(all_masks, iou_threshold=0.5)
write_gpkg(merged, "objects.gpkg", crs=src.crs)
```

The load-bearing non-ML parts:

- **Chip overlap**: 10–15% overlap lets objects straddling a chip boundary be picked up in at least one chip.
- **Mask merging**: duplicated masks across overlapping chips are merged by IoU-NMS in **geographic coordinates**, not pixel coordinates — the same mask appears at different pixel positions in two different chips.
- **CRS preservation**: every mask is converted from chip-local pixel space to the mosaic's CRS via the mosaic's affine transform.
- **Simplification**: SAM's output polygons have many vertices; simplify to a tolerance that keeps the shape and reduces downstream file size (`shapely.simplify`).

### Compute budgeting

The SAM ViT-H image encoder is the dominant cost; it processes one 1024×1024 input in ~1 s on an A100. A full Sentinel-2 scene (100×100 km at 10 m = 10980×10980 pixels, 121 chips at 1024-pixel tiling with 10% overlap) is ~2 minutes of encoder time. A country-scale task is hours-to-days on a modest GPU and benefits from MobileSAM or mask-decoder-only fine-tunes.

## Vectorisation and attribute joining

SAMGEO's `tiff_to_vector` converts a mask raster to polygons via [`rasterio.features.shapes`](https://rasterio.readthedocs.io/en/stable/api/rasterio.features.html#rasterio.features.shapes); the output is a GeoDataFrame with:

- `geometry` (shapely Polygon / MultiPolygon in the raster's CRS).
- `value` (the integer mask ID / class).
- `area` (computed by `gdf.to_crs(utm).area`).
- any additional attributes joined from a prompt (e.g., class from the detector, confidence from SAM).

### Downstream joins the analyst cares about

- **Attribute join against admin boundaries**: country / county / parcel-level counts.
- **Attribute join against land-cover reference** ([ESA WorldCover](https://esa-worldcover.org/), [Dynamic World](https://dynamicworld.app/), [MapBiomas](https://mapbiomas.org/), [NLCD](https://www.mrlc.gov/data/nlcd-2019-land-cover-conus)): filter false positives (e.g., exclude "buildings" predicted on water).
- **Temporal join**: pair with an earlier date's output to produce change.
- **Attribute join against an existing cadastral layer**: deduplicate against known buildings; focus on new / changed.

Chapter 04's recipe is the raster side of this; chapter 05 is the mask side; the two compose into a production pipeline.

## Evaluation discipline for a SAMGEO pipeline

Prompt-driven and automatic-mask output cannot be evaluated the same way as a fixed-class segmentation model.

### For box-prompted SAM

- **Per-prompt mask quality**: IoU against a hand-labelled ground-truth polygon on a validation set.
- **End-to-end detector × SAM performance**: joint AP or F1 — a false negative of the detector is a missed target; a bad mask from SAM is a bad polygon.

### For LangSAM / text-prompted SAM

- **Vocabulary-specific F1**: build a labelled test set for each prompt class ("building", "swimming pool", "solar panel"); report per-class F1 at the deployment confidence threshold.
- **False-positive audit**: run on a region where the prompt should return zero; report the false-positive rate.

### For automatic-mask generation

- **Coverage + completeness**: on a labelled benchmark (a sample of objects a human has outlined), what fraction are returned at IoU ≥ threshold.
- **Fragmentation metric**: are single large objects over-split into many small pieces? Report the mean number of returned masks per true object at IoU ≥ 0.5.

### Per-region + per-biome slicing

Just like chapter 04: **report metrics per ecoregion / biome / country**. SAM's image encoder has biases from its training distribution; its mask quality is often systematically worse on arid or snow-covered landscapes relative to temperate. Surface this.

## Where SAMGEO fits in a regulated product

SAMGEO is a **tool** in the geospatial product's engineering toolbox, not a ship-the-model artefact.

- **For analyst productivity tooling** — "give analysts a QGIS-integrated tool to one-click extract a polygon" — SAMGEO is the production implementation. Ship it in the GIS team's toolchain and build the UX.
- **For scaled batch extraction** (country-scale buildings, state-scale deforestation) — SAMGEO is the inference harness; the outputs feed into the downstream data product; the data product has its own evaluation discipline from chapter 04.
- **For regulated / legal-evidence output** — SAMGEO alone is not enough. The classification decisions must be grounded in a trained, evaluated, auditable model; SAM contributes as the mask-refinement step inside a larger auditable pipeline.

### Operator-in-the-loop as the natural UX

The natural UX for SAMGEO-backed products is **operator-in-the-loop**: the analyst sees the model's proposed mask on their map; accepts, rejects, or adjusts; the mask + decision is logged; over time the rejections feed back into either a detector fine-tune or a LangSAM prompt-vocabulary tune. This pattern is identical in shape to the retail / security operator loop in chapter 06 and to the radiologist adjudication loop in chapter 02 — it is the common loop of all three verticals.

## Summary

- SAMGEO / `segment-geospatial` wraps SAM / SAM 2 for georeferenced raster tiles — managing tile-batch inference, CRS preservation, vectorisation to polygons in the input CRS, and text / box / point prompting.
- SAM alone breaks on geospatial on three predictable axes (georeferencing, tile-batch over mosaics, image-statistics shift). SAMGEO closes those gaps; it is the ecosystem-glue library the vertical standardised on.
- Prompt strategies: box prompts for detector-driven production, point prompts for irregular targets, text prompts (LangSAM) for ad-hoc analyst exploration — with LangSAM explicitly not suitable for auditable regulated classification.
- Variants matter: SAM ViT-H / SAM 2 for mask quality; MobileSAM for analyst responsiveness; HQ-SAM for fine-edged small objects; LangSAM for text; vertical fine-tunes (e.g., RSPrompter, SAM-Road) when the baseline measurably fails.
- Tile-batch inference requires 10–15% chip overlap, georeference-space mask-merging, CRS preservation, and polygon simplification. Compute scales roughly linearly with pixel count; country-scale jobs are hours-to-days on a single GPU.
- Evaluation is prompt-mode-specific: per-prompt IoU for boxes, per-class F1 + false-positive audit for text prompts, coverage + fragmentation for automatic generation; always slice by ecoregion / biome.
- In a regulated / production pipeline SAMGEO is a tool, not an artefact — it accelerates analyst work, backs scaled batch extraction, and plugs into operator-in-the-loop UXs; it does not replace an auditable, trained, evaluated model where regulated-evidence output is required.
- Next chapter: industrial / retail / security CV — face recognition reported with NIST FRVT, person re-identification, anomaly detection (PatchCore / PaDiM / Reverse Distillation), action recognition, operator-in-the-loop review.
