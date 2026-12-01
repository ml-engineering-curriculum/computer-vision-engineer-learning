# Geospatial / Remote Sensing — Multispectral Imagery, Change Detection, Super-Resolution

## Why this matters

A geospatial CV pipeline is not "a CV pipeline that happens to use satellite images." It is a pipeline whose inputs are **georeferenced raster tiles** carrying a coordinate reference system, multiple spectral bands at per-band ground-sample-distance (GSD), acquisition metadata (sun angle, off-nadir angle, cloud mask, atmospheric correction level), and outputs that must be **vector polygons or raster predictions in the same CRS as the input**, time-stamped, and readable by a GIS analyst in QGIS or ArcGIS. Getting any of these wrong makes the output un-usable downstream, no matter how good the segmentation head is.

The vertical ships two shapes of CV workflow that cover most production geospatial-ML work:

- **Pixel-level predictions on a tile**: land-cover classification, building / road / crop / water segmentation, cloud / shadow masking, damage assessment after disaster.
- **Pair-of-dates or time-series change detection**: deforestation monitoring, flood extent, urban expansion, burn-scar mapping, agricultural monitoring, illegal construction, military installations.

Super-resolution is a cross-cutting primitive (one source, two sources, multi-image) that both workflows reuse when the available feed's resolution is coarser than the task demands.

This chapter walks the feed landscape, the data-format + geometry layer, the multispectral / hyperspectral vocabulary, the production recipe for change detection, and the role of super-resolution. Chapter 05 handles SAM-based segmentation specifically.

## The feed landscape — what imagery, who owns it, how to get it

Five families of feeds make up the majority of production remote-sensing ML:

### Open / free, moderate resolution

- **[Sentinel-2](https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-2) (ESA, Copernicus)** — 13 bands, 10 m / 20 m / 60 m per band depending on spectrum, 5-day revisit (with the pair of satellites), global, free. The workhorse feed for any open-data geospatial ML. [Level-2A](https://sentinels.copernicus.eu/web/sentinel/user-guides/sentinel-2-msi/product-types/level-2a) is atmospherically corrected (surface reflectance) and is almost always the right product.
- **[Landsat 8/9](https://landsat.gsfc.nasa.gov/) (USGS/NASA)** — 11 bands, 30 m per band (15 m pan), 8-day revisit (two-satellite), global, free. Longest continuous Earth-observation archive (Landsat-5 onwards: over 40 years). [Level-2 Collection 2](https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products) is surface reflectance + surface temperature.
- **[Sentinel-1](https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-1)** — synthetic-aperture radar (C-band), cloud-penetrating, day-night, dual-pol; essential when optical bands are not an option (persistent cloud, night, flood through cloud). Known for its own data-processing stack (SNAP, ESA Beta / Sigma / Gamma-naught, polarimetric products).
- **[MODIS](https://modis.gsfc.nasa.gov/)** / **[VIIRS](https://ncc.nesdis.noaa.gov/VIIRS/)** — 250 m–1 km, daily, global; coarse but fast for continental-scale change.

### Commercial, high resolution

- **[Maxar](https://www.maxar.com/)** (WorldView-1/2/3/4, GeoEye, Legion) — 30 cm – 1.5 m pan-sharpened, 8-band MS (WorldView-3), tasked / on-order. Premium for sub-metre work: individual-building footprint detail, vehicle detection, infrastructure damage. Expensive.
- **[Planet Labs](https://www.planet.com/)** — PlanetScope (3 m, daily global); SkySat (50 cm, tasked, sub-daily). The practical daily-global product; the ML sweet-spot for "daily monitoring at moderate resolution."
- **[Airbus Pléiades](https://intelligence.airbus.com/imagery/constellation/pleiades/) + Pléiades Neo** — 30 cm – 50 cm, tasked. Premium European alternative to Maxar.
- **[Capella](https://www.capellaspace.com/)** / **[ICEYE](https://www.iceye.com/)** — commercial SAR, sub-metre, tasked.

### Climate / science feeds

- **[NASA Earthdata](https://www.earthdata.nasa.gov/)** — a huge umbrella (MODIS, VIIRS, SMAP, GEDI, ICESat, ECOSTRESS, GRACE, etc.); specialist for atmospheric / climate / hydrological / forest / cryosphere ML.
- **[ESA Copernicus](https://www.copernicus.eu/)** — the Sentinel family + Copernicus Services.
- **[USGS EarthExplorer](https://earthexplorer.usgs.gov/)** — all USGS imagery including historical.
- **[Digital Earth Africa](https://www.digitalearthafrica.org/)** — curated Africa-focused data cube.

### Aerial / airborne

- **[USGS 3DEP](https://www.usgs.gov/3d-elevation-program)** — US airborne LiDAR; sub-metre point clouds; the reference elevation product.
- **[NAIP](https://naip-usdaonline.hub.arcgis.com/)** — 60 cm aerial orthoimagery over the continental US; 2-year cadence.
- **UAV** — mission-specific, centimetre resolution, ultra-high-frequency.

### Global tile catalogues

- **[Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/)** — hosted [STAC](https://stacspec.org/) catalogue of Sentinel-1/2, Landsat, NAIP, and more, with a free Python API and generous compute quota. Default starting place for a Sentinel-2 or Landsat workflow.
- **[AWS Open Data — Earth on AWS](https://registry.opendata.aws/)** — hosts Sentinel-2, Landsat Collection 2, Maxar Open Data, NAIP, and more as [Cloud-Optimised GeoTIFFs](https://www.cogeo.org/).
- **[Google Earth Engine](https://earthengine.google.com/)** — browser- and Python-first analytical platform with most public feeds pre-ingested; the fastest way from "idea" to "continental-scale analysis", with the trade-off that GEE's ML inference is limited vs a PyTorch + GPU workflow.

The staff-altitude practice: pick the feed family that matches the **required resolution × revisit × cost × licensing** rather than optimising for the deepest archive. A deforestation monitor needs daily revisit at 3 m (Planet) more than 30 cm once-a-year (Maxar); a precision damage assessment needs 30 cm once (Maxar) more than daily 3 m.

## The data-format + geometry layer

### GeoTIFF and Cloud-Optimised GeoTIFF (COG)

[GeoTIFF](https://www.ogc.org/standard/geotiff/) is TIFF with geospatial metadata — CRS, affine transform mapping pixel to world, band semantics. Every ingested raster is a GeoTIFF (or the vendor-specific equivalent is converted to one).

[Cloud-Optimised GeoTIFF (COG)](https://www.cogeo.org/) is a GeoTIFF arrangement (internal tiling + overviews + byte-range-friendly) that allows **HTTP range reads** — a client can request just the pixels it needs over the network without downloading the full file. This is the ML-friendly format for cloud-hosted catalogues and is the format the Planetary Computer / AWS Open Data serve.

### STAC — the catalogue standard

[SpatioTemporal Asset Catalog (STAC)](https://stacspec.org/) is the JSON standard for cataloguing geospatial raster + vector assets with a common schema. A STAC item describes one asset: ID, bbox, datetime, properties (sensor, cloud cover, etc.), assets (links to the raster files). STAC catalogues are queryable via [`pystac-client`](https://pystac-client.readthedocs.io/) with CQL-2 filters. Any serious geospatial ML pipeline queries a STAC catalogue, filters by bbox + time + cloud cover + processing level, downloads what it needs, and processes.

### Coordinate reference systems — the single biggest source of silent bugs

[EPSG codes](https://epsg.io/) identify CRSs. The ones to know:

- **[EPSG:4326](https://epsg.io/4326)** — WGS84 lat/lon, unprojected, degrees. The universal lingua franca; vectors ship in 4326 by default; **you cannot measure area in 4326 because degrees are not metres**.
- **[EPSG:3857](https://epsg.io/3857)** — Web Mercator; web-map projection; area is distorted especially near poles.
- **UTM zones** — [EPSG:32601–32660](https://epsg.io/32632) (north) / [EPSG:32701–32760](https://epsg.io/32732) (south); local metric projection; sub-km distances accurate to within tens of metres; the default for most moderate-scale analysis.
- **Local / national grids** — e.g. [EPSG:27700](https://epsg.io/27700) (UK OSGB), [EPSG:2154](https://epsg.io/2154) (France Lambert-93); the authoritative projection for national-level analysis in that country.

Rules the ML engineer must internalise:

1. **Never do area / distance arithmetic in EPSG:4326**. Reproject to UTM (or a local metric CRS) first.
2. **All operands of a spatial join or difference must be in the same CRS**. Reprojection is cheap and non-optional.
3. **When saving vector outputs, always embed the CRS in the file**. GeoPackage / GeoJSON / Shapefile all support it; a CRS-less file is a time bomb for the downstream GIS team.
4. **When reprojecting rasters, pick the resampling method per data type**: bilinear / cubic for continuous bands (reflectance, elevation); nearest for categorical bands (class masks, cloud masks).

Libraries: [`rasterio`](https://rasterio.readthedocs.io/) wraps GDAL for raster I/O + reprojection; [`geopandas`](https://geopandas.org/) + [`shapely`](https://shapely.readthedocs.io/) + [`fiona`](https://fiona.readthedocs.io/) for vectors; [`pyproj`](https://pyproj4.github.io/pyproj/stable/) for CRS math; [`xarray`](https://xarray.dev/) + [`rioxarray`](https://corteva.github.io/rioxarray/) for multi-dimensional raster stacks; [`stackstac`](https://stackstac.readthedocs.io/) for turning a STAC search into an `xarray.Dataset` in one line.

### Orthorectification

An as-captured satellite image is a projection of the Earth's surface onto the sensor plane distorted by (1) sensor geometry, (2) off-nadir look angle, (3) terrain elevation, (4) Earth curvature, (5) atmospheric refraction. **Orthorectification** removes these distortions using a digital elevation model (DEM) and sensor-geometry metadata to produce a planimetrically correct image in map coordinates.

For most ML work, the vendor's standard product is already orthorectified:

- **Sentinel-2 Level-1C / Level-2A** — orthorectified.
- **Landsat Collection 2 Level-1 / Level-2** — orthorectified.
- **Maxar Standard products** — orthorectified; ortho-ready requires user processing.
- **Planet PlanetScope** — delivered as either basic (not orthorectified) or orthorectified (`ortho_analytic_*`); use the orthorectified product.

Where orthorectification matters to the ML engineer:

1. **Pixel-level change detection requires sub-pixel multi-date alignment**. Even orthorectified products from different sensors or different acquisition geometries have residual mis-registration of fractions of a pixel to a few pixels. Mis-registration causes false-positive change pixels along every edge.
2. **High-relief terrain** — mountains especially — amplifies orthorectification error. For mountainous analyses the DEM used by the ortho step matters.
3. **Different providers use different DEMs**. Sentinel-2 uses the [Copernicus DEM](https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model); Landsat uses a different DEM; cross-sensor comparisons can have systematic offsets from this alone.

Staff-altitude practice: **check co-registration on every multi-date pipeline**. The check is simple — pick a stable reference feature (a road intersection, a building corner), overlay the two dates, measure the shift. If it is >1 pixel, co-register before change detection.

## Multispectral and hyperspectral vocabulary

A standard digital-camera RGB image has **three bands**: red, green, blue. A multispectral image has more — Sentinel-2 has 13, Landsat 8/9 has 11, Maxar WorldView-3 has 8. A hyperspectral image has hundreds — narrow contiguous bands across the spectrum.

### The Sentinel-2 bands as a reference

| Band | Name | Wavelength (nm) | GSD (m) | Primary use |
|---|---|---|---|---|
| B01 | Coastal aerosol | 443 | 60 | Aerosol correction |
| B02 | Blue | 490 | 10 | True-colour composite |
| B03 | Green | 560 | 10 | True-colour composite + vegetation |
| B04 | Red | 665 | 10 | True-colour composite + vegetation |
| B05 | Red edge 1 | 705 | 20 | Vegetation health |
| B06 | Red edge 2 | 740 | 20 | Vegetation health |
| B07 | Red edge 3 | 783 | 20 | Vegetation health |
| B08 | NIR | 842 | 10 | NDVI + vegetation |
| B8A | Narrow NIR | 865 | 20 | NDVI refinement |
| B09 | Water vapour | 940 | 60 | Atmospheric correction |
| B10 | SWIR cirrus | 1375 | 60 | Cirrus-cloud detection |
| B11 | SWIR 1 | 1610 | 20 | Moisture + snow + burned area |
| B12 | SWIR 2 | 2190 | 20 | Moisture + burned area |

Implications for an ML pipeline:

- **Bands have different GSDs**. A naïve `np.stack` across bands assumes a common resolution; either upsample the coarse bands (bilinear), downsample the fine bands (average), or train per-resolution subnetworks. The standard practice is resample all bands to the finest resolution of the bands the model uses (usually 10 m for Sentinel-2).
- **Band order is not a given**. Different providers order bands differently; different file formats order differently; always key by name, not index.
- **Spectral indices are feature-engineered inputs that can beat a raw CNN** on small datasets. The most common:
  - **NDVI** (Normalised Difference Vegetation Index) = `(NIR - Red) / (NIR + Red)` — vegetation health.
  - **NDWI** (Normalised Difference Water Index) = `(Green - NIR) / (Green + NIR)` — water detection.
  - **NDBI** (Normalised Difference Built-up Index) = `(SWIR - NIR) / (SWIR + NIR)` — built-up areas.
  - **NBR** (Normalised Burn Ratio) = `(NIR - SWIR2) / (NIR + SWIR2)` — burn-scar mapping.
  - **NDSI** (Normalised Difference Snow Index) = `(Green - SWIR1) / (Green + SWIR1)` — snow.
  Compute these as additional input channels when the task is a vegetation / water / built / burn / snow task; the regularisation almost always helps when training data is scarce.

### Hyperspectral

Hyperspectral sensors — [NASA AVIRIS / AVIRIS-NG](https://aviris.jpl.nasa.gov/), [EnMAP](https://www.enmap.org/), [PRISMA](https://www.asi.it/en/earth-science/prisma/), [EMIT](https://earth.jpl.nasa.gov/emit/) — produce hundreds of narrow-band channels enabling direct spectral-signature identification: mineral mapping, specific vegetation species, methane plumes, oil spills. Hyperspectral ML uses:

- **Dimension reduction** (PCA or deep encoders) is typical to make the input tractable.
- **3D convolutional networks** that convolve across the spectral axis.
- **1D networks per pixel** — the spectral signature is a 1D "spectrum", classify each pixel independently.
- **Band selection** — pick the most informative bands and discard the rest.

Hyperspectral remains niche-but-growing in production; for most commercial geospatial ML the multispectral stack is the target.

### SAR — synthetic-aperture radar

SAR is categorically different from optical:

- **Day/night, cloud-penetrating** — the single biggest reason to use it.
- **Measurements are coherent complex numbers**, not reflectance intensities; the typical ML input is the log-amplitude.
- **Speckle** is the dominant noise; multi-look averaging or ML-based speckle filtering is a pre-processing step.
- **Polarisation** matters — VV, VH, HH, HV; cross-pol vs co-pol carries different information.
- **The physics are different**: dielectric constant + surface roughness drive backscatter, not visible-light reflectance; interpretation is less intuitive.

Sentinel-1 (open, global, 6–12 day revisit) + Capella / ICEYE (commercial, high-res) are the main SAR feeds. ML workflows for SAR: ship detection on the ocean, flood mapping through cloud, deformation (InSAR) analysis of ground subsidence. The ML discipline is similar to optical, but the **pre-processing stack is heavier** (SNAP, GAMMA, ISCE, SnapPy) and the specific-band semantics of optical don't transfer.

## Change detection — the canonical production workflow

Change detection = "given images of the same area at two (or more) times, identify what changed." It is the most frequent production geospatial-ML task.

### Three taxonomic approaches

1. **Pixel-wise difference + thresholding**. Classical. NDVI-difference-thresholded for vegetation loss; NBR-difference for burn scars; simple to implement, interpretable, known failure modes (phenology drift, sun-angle differences, cloud shadows).
2. **Classify-then-compare**. Classify each date independently with a land-cover model; difference the class labels. Interpretable change categories ("forest → bare"), inherits the per-date classifier's error at every pixel, propagates as change in combination.
3. **Deep bi-temporal / multi-temporal networks**. Modern approach. A single network ingests both dates (or N dates), outputs a change map directly. Architectures: [BIT](https://arxiv.org/abs/2103.00208) (CVPR 2022), [SNUNet-CD](https://ieeexplore.ieee.org/document/9355241), [ChangeFormer](https://arxiv.org/abs/2201.01293), [ChangeStar](https://arxiv.org/abs/2108.07002). Benchmarks: [LEVIR-CD](https://justchenhao.github.io/LEVIR/), [WHU-CD](http://gpcv.whu.edu.cn/data/building_dataset.html), [OSCD](https://rcdaudt.github.io/oscd/), [S2Looking](https://github.com/S2Looking/Dataset), [xView2](https://xview2.org/) (damage assessment).

### The production recipe

A production bi-temporal change-detection pipeline:

```python
import pystac_client, stackstac, rioxarray
import numpy as np
import torch
from odc.stac import load as odc_load

# 1. STAC search for before/after Sentinel-2 L2A
catalog = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
bbox = [-61.6, -3.5, -61.0, -3.0]  # Amazon region, degrees
search_before = catalog.search(
    collections=["sentinel-2-l2a"], bbox=bbox,
    datetime="2022-07-01/2022-07-31",
    query={"eo:cloud_cover": {"lt": 10}},
)
search_after = catalog.search(
    collections=["sentinel-2-l2a"], bbox=bbox,
    datetime="2024-07-01/2024-07-31",
    query={"eo:cloud_cover": {"lt": 10}},
)

# 2. Load as xarray with chosen bands at 10 m
bands = ["B02", "B03", "B04", "B08"]  # BGR + NIR
before = stackstac.stack(list(search_before.items()), assets=bands, resolution=10)
after = stackstac.stack(list(search_after.items()), assets=bands, resolution=10)

# 3. Median mosaic over the month to suppress clouds + atmosphere variation
before_mosaic = before.median(dim="time").compute()
after_mosaic = after.median(dim="time").compute()

# 4. Co-register check
#    If RMSE > 1 px against a reference (phase correlation or AROSICS), apply an offset.
#    This block is skipped for clarity; production code must have it.

# 5. Pass through the ChangeFormer-shaped model
model = load_model("changeformer_s2_deforestation.pt")
chip_size = 256
for i in range(0, H, chip_size):
    for j in range(0, W, chip_size):
        a = before_mosaic[..., i:i+chip_size, j:j+chip_size]
        b = after_mosaic[..., i:i+chip_size, j:j+chip_size]
        change = model(a, b)  # (1, H, W) probability map
        write_cog(change, out_path, window=(i, j))

# 6. Vectorise above a threshold + cross-reference with existing admin boundaries
#    (GeoPackage or shapefile output in a documented CRS).
```

The **non-ML** parts of this pipeline are load-bearing:

- STAC search with explicit cloud filter.
- Median compositing over a month to kill cloud + sensor artefacts (NDVI median composites are a standard trick).
- The co-registration check — [AROSICS](https://github.com/GFZ/arosics) is a reference open-source tool for sub-pixel multi-sensor co-registration.
- Tile-wise inference with overlapping windows for seam-free output.
- Vectorisation with a cross-reference to external boundaries (so a predicted "change" inside a known cleared agricultural field is not reported as deforestation).

### Known failure modes to pre-register

Every change-detection system fails on at least these modes. The staff-altitude practice is to pre-register them in the Model Card / Failure-Mode catalogue:

- **Phenological change**: deciduous trees losing leaves between winter and summer is "change" that is not deforestation. Mitigation: match seasons; use NBR instead of NDVI for burn-scar tasks; use a model trained with phenology-paired samples.
- **Sun-angle + atmospheric drift**: different acquisition sun elevations change shadows and radiance even over unchanged ground. Mitigation: atmospheric correction (L2A), median compositing.
- **Cloud + shadow leakage**: cloud masks are imperfect; a residual cloud over a forest pixel reads as change. Mitigation: aggressive cloud-mask thresholding; multi-date median composite; cloud-shadow mask.
- **Co-registration slop**: 1-pixel shift between dates creates false change along every high-contrast edge. Mitigation: AROSICS or equivalent.
- **Phenology-driven agricultural cycles**: harvested fields look like loss. Mitigation: exclude known cropland with an auxiliary land-cover mask (ESA WorldCover, Dynamic World, Global Land Cover).
- **Seasonal water-level variation**: river banks shift seasonally. Mitigation: multi-year season-matched reference, or a river-specific model.

## Super-resolution for remote sensing

Super-resolution is the second workhorse CV primitive on the geospatial side. Use cases:

- **Enabling a coarser feed for a finer task**: train a 10 m → 2.5 m model on paired Sentinel-2 + Planet imagery; apply to Sentinel-2 to approximate PlanetScope resolution.
- **Bridging a sensor gap**: Landsat / Sentinel-2 cross-sensor harmonisation.
- **Historical archive uplift**: upscaling old Landsat-5 to the modern Landsat-8/9 resolution for consistent time-series.
- **Pan-sharpening**: Maxar / WorldView / Pléiades deliver a high-res pan band + lower-res MS bands; the pan-sharpened product combines them. This is a near-universal pre-processing step for high-res products.

### Methods

- **Classical pan-sharpening**: [Brovey](https://en.wikipedia.org/wiki/Pan-sharpened_image), [IHS](https://en.wikipedia.org/wiki/HSL_and_HSV), [Gram-Schmidt](https://doi.org/10.1109/36.544585), [PCA]. Implemented in GDAL / Orfeo Toolbox. Fast, interpretable, limited.
- **CNN super-resolution**: [SRCNN](https://arxiv.org/abs/1501.00092), [EDSR](https://arxiv.org/abs/1707.02921), [RCAN](https://arxiv.org/abs/1807.02758), [SwinIR](https://arxiv.org/abs/2108.10257) — re-usable from standard-image SR with multi-channel adaptation.
- **Cross-sensor SR**: specialised for Sentinel-2 → Planet / Maxar; [S2MS-GAN](https://arxiv.org/abs/2006.15741) and similar approaches.
- **Multi-image / temporal SR**: [DeepSUM](https://arxiv.org/abs/1907.06490), [MISR-WD](https://arxiv.org/abs/2007.03107); use overlapping acquisitions as additional information.
- **Diffusion-based SR**: [SR3](https://arxiv.org/abs/2104.07636), [DiffBIR](https://arxiv.org/abs/2308.15070) ported to remote sensing; emerging line.

### The evaluation trap

Image-domain super-resolution papers routinely report PSNR / SSIM that imply visually sharp output but **do not predict downstream-task performance**. A super-resolved output that is PSNR-32 and visually crisp can be worse for segmentation / detection than the low-resolution input because the SR model hallucinates plausible-but-wrong spectral content. Staff-altitude practice: **evaluate SR by downstream task accuracy, not image-quality metrics.**

### The hallucination risk

In a regulated / evidence context (defence targeting, insurance claim, legal evidence), using a super-resolved image **as evidence** is a legal and ethical minefield — the model is producing content that is a plausible interpolation, not a measurement. The staff practice is to **use SR to help the model make better decisions, not to make claims about "what is really there"**. Document the SR step in the Model Card and audit any user-facing product for over-claims.

## The TorchGeo + geospatial-ML toolchain

- [**TorchGeo**](https://torchgeo.readthedocs.io/) — PyTorch-native geospatial datasets + models + transforms. Wraps [many open benchmarks](https://torchgeo.readthedocs.io/en/stable/api/datasets.html); provides geospatial samplers (random bbox, grid sampler), pre-trained models ([Satlas](https://arxiv.org/abs/2211.15660), [SSL4EO](https://arxiv.org/abs/2211.07044), [FG-BG](https://arxiv.org/abs/2206.08365) etc.), and loss / eval glue. The default PyTorch entry point.
- **[RasterVision](https://rastervision.io/)** — AWS-maintained framework for geospatial semantic segmentation / object detection / chip classification with a reproducible pipeline-config approach.
- **[`segmentation-models-pytorch`](https://github.com/qubvel/segmentation_models.pytorch)** — generic segmentation library; most TorchGeo / RasterVision workflows use it under the hood for the model.
- **[Orfeo Toolbox (OTB)](https://www.orfeo-toolbox.org/)** — classical remote-sensing processing (classification, segmentation, radiometric correction); not deep-learning but the reference baseline for a lot of operational pipelines.
- **[GDAL](https://gdal.org/)** — the omnipresent raster + vector I/O C library behind almost everything; `gdalwarp`, `gdal_translate`, `ogr2ogr` CLI tools are daily-driver in a terminal.
- **[ESA SNAP](https://step.esa.int/main/toolboxes/snap/)** — the Sentinel Application Platform; dominant for Sentinel-1 SAR processing specifically.

### Pre-trained remote-sensing foundation models

The last few years have produced a wave of remote-sensing pretrained encoders, each with different pretraining data + strategy:

- **[Prithvi / Prithvi-2](https://huggingface.co/ibm-nasa-geospatial)** (IBM + NASA) — ViT pre-trained on Harmonized Landsat-Sentinel-2.
- **[Satlas Pretrain](https://satlas-pretrain.allen.ai/)** (Allen AI) — large Sentinel-2 + NAIP pretrain.
- **[SatMAE](https://github.com/sustainlab-group/SatMAE)** — masked autoencoder pretraining.
- **[DOFA](https://arxiv.org/abs/2403.15356)** (TU Munich) — foundation model across modalities.
- **[Clay](https://clay-foundation.github.io/model/)** — open foundation model for remote-sensing.
- **[SpectralGPT](https://arxiv.org/abs/2311.07113)** — multispectral-specific.

Staff-altitude practice: **start with a pre-trained remote-sensing backbone, not an ImageNet backbone**. Satellite imagery has different statistics (12-band tensors vs 3-band RGB, different scale of features, no faces or cars); ImageNet transfer learning is a worse starting point than a dedicated pretrain.

## Labelling and evaluation specifics

### Labelling

- **Vector polygons in a documented CRS** are the canonical label. GeoPackage / Shapefile / GeoJSON ship.
- **QGIS** or **[Groundwork](https://groundwork.azavea.com/)** are the dominant annotation tools; many ML platforms (Encord, Labelbox, Datature) have geospatial support.
- **Geographic sampling** matters for evaluation — a random train / test split that lets neighbouring tiles leak across sets is a classic trap. Split by region, ecoregion, or non-overlapping polygon.

### Evaluation

- **Per-class IoU / F1** — standard for segmentation.
- **Per-region slice**: break out metrics by ecoregion, climate zone, country; cross-region generalisation is the dominant failure mode.
- **Per-season slice**: break out metrics by season to surface phenology failures.
- **Per-sensor slice**: if the model is trained on Sentinel-2 and expected to work on PlanetScope, measure the per-sensor accuracy.
- **Area-aware reporting**: a per-pixel F1 of 0.80 with most positives in one dense region is different from 0.80 across many sparse regions; report hectare-level error alongside pixel-level F1 for policy-relevant tasks (deforestation, flood extent).

## What the CV engineer does NOT own on the geospatial side

- **The cartographic product**. The downstream map, tile server, symbology, basemap, user-facing GIS layer — that is the GIS team or product org. The CV engineer outputs raster + vector in a documented CRS.
- **The authoritative reference data**. Which cadastral / administrative / land-use layer is "authoritative" is a policy + legal + data-governance decision, not a CV decision. The CV engineer joins against what the organisation tells them to join against.
- **Defence imagery licensing / ITAR / EAR**. The CV engineer refuses to onboard Maxar / commercial defence imagery to systems not cleared for it; the licensing is a legal / compliance decision.
- **GDPR / privacy of sub-metre imagery**. Sub-metre imagery of urban areas can resolve people. Any system that stores or processes such imagery needs a legal review; the CV engineer flags it to the governance / legal team.

## Summary

- The geospatial / remote-sensing feed landscape is a mix of open (Sentinel-1/2, Landsat 8/9, MODIS, NAIP) and commercial (Maxar, Planet, Airbus, Capella, ICEYE); the feed choice is driven by resolution × revisit × cost × licensing, not archive depth.
- The data layer is GeoTIFF / COG raster + STAC catalogues + GeoJSON / GeoPackage vectors, all in an explicit coordinate reference system. Reproject early; never do area arithmetic in EPSG:4326; always embed the CRS.
- Orthorectification + sub-pixel multi-date co-registration are non-optional for change detection; an uncorrected pipeline produces false-positive change along every high-contrast edge.
- Multispectral vs hyperspectral: Sentinel-2's 13 bands are the standard reference; compute spectral indices (NDVI / NDWI / NDBI / NBR / NDSI) as additional channels; hyperspectral is specialist. SAR (Sentinel-1) is the cloud / night alternative.
- Change-detection ships as a deep bi-temporal / multi-temporal network ([ChangeFormer](https://arxiv.org/abs/2201.01293), [BIT](https://arxiv.org/abs/2103.00208), [ChangeStar](https://arxiv.org/abs/2108.07002)) plus the non-ML scaffold (STAC search → median composite → co-register → tile-wise inference → vectorise with cross-reference). Known failure modes are pre-registered.
- Super-resolution is a cross-cutting primitive; evaluate by downstream-task accuracy, not image-quality metrics; be careful about SR as "evidence" in a regulated use-case.
- TorchGeo + Rasterio + rioxarray + stackstac + PySTAC-client is the PyTorch-native workflow; GDAL + OTB + SNAP is the operational baseline toolchain; remote-sensing pretrained encoders ([Prithvi](https://huggingface.co/ibm-nasa-geospatial), [Satlas](https://satlas-pretrain.allen.ai/), [SatMAE](https://github.com/sustainlab-group/SatMAE), [Clay](https://clay-foundation.github.io/model/)) are strict improvements over ImageNet transfer learning.
- Next chapter: SAM / SAM 2 wrapped for geospatial tiles — the SAMGEO / segment-geospatial recipe.
