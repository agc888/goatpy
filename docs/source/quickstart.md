# Quickstart

Load the MALDI acquisition and register it against the H&E image. If you
have QuPath annotations from the same slide, pass their GeoJSON export.

```python
import goatpy as gp

maldi = gp.load_maldi("my_sample.imzML", zarr_path="my_sample.maldi.zarr")
sdata = gp.align_spatialdata(
    maldi,
    he_path="my_sample.svs",
    geojson_path="annotations.geojson",  # optional; omit if unavailable
)
```

Keep the Zarr cache available while working with either object. To test a
different alignment, pass the original `maldi` to `align_spatialdata` again.

## Normalise, cluster, and inspect the result

```python
sdata = gp.normalize_spatialdata(sdata, table_name="maldi_adata", method="TIC")
sdata = gp.graphpca_spatialdata(sdata, n_components=30, alpha=0.5, n_neighbors=10)
sdata = gp.get_kmean_clusters(sdata, n_clusters=8)

from napari_spatialdata import Interactive

Interactive([sdata]).run()
```

GraphPCA materialises a dense intensity matrix. For large datasets, see
the [disk-backed tutorial](guides/Tutorials/disk_backed_maldi.ipynb) for
details on lazy loading and cache reuse.
