# Loading and aligning MALDI with H&E or IHC

Use `load_maldi` to extract intensities and `align_spatialdata` to register
the loaded MALDI object. Keep the original MALDI object so you can retry
registration without extracting the spectra again.

```python
import goatpy as gp

maldi = gp.load_maldi(
    "sample.imzML",
    peaks_path="my_peaks.csv",  # optional; omit to use the bundled peak list
    zarr_path="sample.maldi.zarr",
)
aligned = gp.align_spatialdata(
    maldi,
    he_path="sample.svs",
    geojson_path="annotations.geojson",  # optional QuPath export
)
```

Keep the imzML and its matching IBD together when loading. The peaks CSV can
contain a single m/z column with a header. By default, the intensity matrix at
`maldi.tables["maldi_adata"].X` is a Dask array backed by the Zarr extraction
cache. Keep that cache available while working with the loaded or aligned
object. Use `backed=False` when a downstream workflow requires a NumPy matrix.

## Registration and retries

For IHC, pass `ihc_path` instead of `he_path`. The registered image appears
in `aligned.images["he_image"]` or `aligned.images["ihc_image"]`. The registered
pixel centres are in `aligned.tables["maldi_adata"].obsm["spatial"]`. Registration
metadata, including the affine matrix, is in `uns["he_transform"]` on that table.

Inspect the overlay and compare tissue boundaries. If the initial registration
needs adjustment, call `align_spatialdata` again with the original `maldi`
object. Supply `maldi_pixel_um` or `he_pixel_um` if the relevant metadata is
absent or incorrect. A smaller `coarse_rotation_step` searches more angles.
Adjust `buffer_px` if tissue is near the canvas edge.

## Existing workflows

`glyco_spatialdata` and the one-call `load_and_align` remain available for
existing workflows. The disk-backed tutorial compares the older and newer
paths and explains when downstream operations may materialise data.

[Disk-backed MALDI tutorial](Tutorials/disk_backed_maldi.ipynb)

For signatures and defaults, see {py:func}`goatpy.io.load_maldi` and
{py:func}`goatpy.auto_align.align_spatialdata` in the API reference.
