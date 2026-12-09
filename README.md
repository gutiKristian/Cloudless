# Cloudless – Sentinel pipeline

![](https://github.com/gutiKristian/Cloudless/actions/workflows/main.yml/badge.svg?branch=dev)

Sentinel pipeline creates cloudless image mosaics from Sentinel-2 imagery.
You can choose from several algorithms.

The project was developed as part of a bachelor's thesis at Masaryk University.


### Per-pixel algorithms

- Max NDVI
- Median
- s2cloudless ML model (requires an L1C dataset)

### Per-tile algorithms, with masking based on

- s2cloudless ML model (requires an L1C dataset)
- Sentinel-2 scene classification layer (SCL)
- Average NDVI value in the tile (experimental)


### Sentinel pipeline downloader

This repository also includes a download utility that simplifies downloading
these datasets.

- Supports L1C and L2A datasets
- Downloads only the data you need, so you don't have to fetch whole datasets
- Filters datasets by properties such as
    - Time (ingestion date, from – to)
    - Area of interest (AOI), defined by a polygon or a tile ID
    - Product type
    - Cloud coverage
    - Custom text search, within the rules of the Copernicus API
- Downloads data from any Copernicus collaborative server (CESNET by default)

**Note:** to download data from a server, you have to set up an account there first.


### Other usage

The pipeline is not limited to cloudless mosaics. You can also use it as a tool for
working with Sentinel-2 data, as a whole or band by band. For instance, you can:

- reproject to a custom CRS
- upsample or downsample to a custom spatial resolution
- compute derived products such as NDVI or the agriculture index (more can be added easily)
- compute masks or thresholds on any band with a few lines of code:

```python
mask = GRANULE["B01"] > 100
```

### Speed

Python is not a fast language, but the pipeline has been built from the very beginning
with speed and memory use in mind. This makes it possible to run several pipeline workers
at the same time.

The pipeline uses the rasterio library, built on top of GDAL, to open the JPEG 2000 imagery.
Decoding is done by the OpenJPEG library and supports multithreading.

To keep memory use down, you can set the maximum number of datasets that are open at once
while a cloudless product is created. This helps on laptops with limited RAM, because these
datasets can be large even for a machine with 16 GB of RAM.
