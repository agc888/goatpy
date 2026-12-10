# QuPath annotations

Export a GeoJSON FeatureCollection from the same H&E image you use for
registration. Keep the coordinates in the image's native pixel space.

## Apply the H&E transform during registration

```python
aligned = gp.align_spatialdata(
    maldi,
    he_path="sample.svs",
    geojson_path="annotations.geojson",
)
ann = aligned.shapes["Annotations"]
print(ann["classification"].unique())
```

GOATPY applies the H&E registration transform to the polygons. To include an
annotation export after an initial registration, rerun `align_spatialdata`
with the original loaded `maldi` and the same registration settings. The
MALDI spectra are reused.

## Add annotations in native image coordinates

Use `add_annotations` on an unregistered H&E object when the polygons already
share its pixel coordinates. This function adds shapes directly and does not
apply the automatic registration transform.

```python
he = gp.he_spatialdata("sample.svs")
he = gp.add_annotations(he, "annotations.geojson")
```

## Check the registered overlay

```python
import spatialdata_plot

aligned.pl.render_images("he_image").pl.render_shapes(
    "Annotations",
    color="classification",
    fill_alpha=0.3,
    outline_alpha=0.9,
).pl.show(coordinate_systems="global")
```

For the native-coordinate import signature, see
{py:func}`goatpy.he_image.add_annotations`.
