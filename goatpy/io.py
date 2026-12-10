import numpy as np
import anndata as ad
import pandas as pd
import geopandas as gpd
import tifffile as tiff
import csv
import pkg_resources
import os
import warnings

from pyimzml.ImzMLParser import ImzMLParser, getionimage
from joblib import Parallel, delayed
from functools import partial
from pathlib import Path

from shapely.geometry import box
from anndata import AnnData
from spatialdata import SpatialData
from spatialdata.models import PointsModel, Image2DModel, TableModel, ShapesModel
from spatialdata.transformations import Identity


def parmap(f, X, nprocs=None):
    """
    Parallel map using joblib (more robust for Jupyter).
    
    Parameters
    ----------
    f : callable
        Function to apply to each element
    X : iterable
        Input data
    nprocs : int, optional
        Number of processes (default: -1, all CPUs)
    
    Returns
    -------
    list
        Results in same order as input
    """
    if nprocs is None:
        nprocs = -1  # Use all CPUs
    
    return Parallel(n_jobs=nprocs, backend='loky')(
        delayed(f)(x) for x in X
    )


def getimage(peak, path, tol = 0.1,reduce_func = sum): 
    p =  ImzMLParser(path) #individual file pointers otherwise parsing is corrupted
    return getionimage(p, peak, tol=tol, reduce_func=reduce_func)
    

def rd_peaks(fn):

    with open(fn, newline='', encoding='utf-8-sig') as f:
        # Detect delimiter by sniffing the first line
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=',\t ')
        except csv.Error:
            dialect = csv.excel  # fallback to comma

        reader = csv.reader(f, dialect)
        header = next(reader)

        # 1. Try to find a column whose name contains 'm/z' (case-insensitive)
        mz_col = next(
            (i for i, h in enumerate(header) if 'm/z' in h.lower()),
            None
        )

        if mz_col is not None:
            col_idx = mz_col
        elif len(header) == 1:
            warnings.warn(
                "No 'm/z' column found. Attempting to infer column with numeric values."
            )
            # Single-column file — read col 0 but skip the header we already consumed
            col_idx = 0
        else:
            warnings.warn(
                "No 'm/z' column found. Attempting to infer column with numeric values."
            )
            # Multi-column, no m/z header found — fall back to column index 1
            col_idx = 1

        data = []
        for row in reader:
            if col_idx >= len(row):
                continue
            val = row[col_idx].strip().strip('"')
            try:
                data.append(float(val))
            except ValueError:
                continue  # skip non-numeric rows

    return data


def rd_peaks_from_package():

    # Try to get the file from the package
    peaks_path = pkg_resources.resource_filename('goatpy', 'data/PEAKS.csv')
    
    if not os.path.exists(peaks_path):
        raise FileNotFoundError(f"PEAKS.csv not found at {peaks_path}")
    
    with open(peaks_path, 'r') as f:
        data = []
        f.readline()  # skip header
        for line in f:
            ss = line.split()
            if ss[0].strip('"') == 'M': 
                continue
            data.append(float(ss[1]))
    return data


def _maldi_pixel_size(metadata):
    for key in ("pixel size (x)", "pixel size x", "pixel size"):
        value = metadata.get(key)
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            return value
    return None


def _source_signature(path):
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _extract_maldi_cache(source, ibd, destination, peaks, tol, chunk_pixels, sources):
    """Extract all requested windows with one read of each acquired spectrum."""
    import zarr

    with ibd.open("rb") as binary:
        parser = ImzMLParser(str(source), ibd_file=binary)
        if not parser.coordinates:
            raise ValueError(f"No spectra found in {source}")
        coords = np.asarray(parser.coordinates, dtype=np.int64)[:, :2] - 1
        if np.any(coords < 0):
            raise ValueError("Expected 1-based imzML coordinates")

        n_pixels = len(coords)
        chunk = min(chunk_pixels, n_pixels)
        root = zarr.open_group(str(destination), mode="w")
        matrix = root.create_array(
            "X", shape=(n_pixels, len(peaks)), chunks=(chunk, len(peaks)), dtype="f4"
        )
        root.create_array("coordinates", data=coords, chunks=(chunk, 2))
        root.create_array("peaks", data=peaks)
        mpi = root.create_array("MPI", shape=(n_pixels,), chunks=(chunk,), dtype="f4")
        lower, upper = peaks - tol, peaks + tol
        for start in range(0, n_pixels, chunk):
            stop = min(start + chunk, n_pixels)
            block = np.empty((stop - start, len(peaks)), dtype=np.float32)
            for row, spectrum in enumerate(range(start, stop)):
                mz, intensity = parser.getspectrum(spectrum)
                if np.any(mz[1:] < mz[:-1]):
                    order = np.argsort(mz, kind="stable")
                    mz, intensity = mz[order], intensity[order]
                left = np.searchsorted(mz, lower, side="left")
                right = np.searchsorted(mz, upper, side="right")
                if np.isfinite(intensity).all():
                    cumulative = np.empty(len(intensity) + 1, dtype=np.float64)
                    cumulative[0] = 0
                    np.cumsum(intensity, dtype=np.float64, out=cumulative[1:])
                    block[row] = cumulative[right] - cumulative[left]
                else:
                    block[row] = [
                        np.sum(intensity[a:b], dtype=np.float64) for a, b in zip(left, right)
                    ]
            matrix[start:stop] = block
            mpi[start:stop] = block.sum(axis=1)

        if sources != [_source_signature(source), _source_signature(ibd)]:
            raise ValueError("The imzML or IBD file changed during extraction")
        root.attrs.update({
            "sources": sources,
            "tolerance_da": tol,
            "maldi_pixel_um": _maldi_pixel_size(parser.imzmldict),
            "complete": True,
        })


def load_maldi(
    imzml_path,
    peaks_path=None,
    *,
    zarr_path=None,
    tol=0.1,
    chunk_pixels=2048,
    backed=True,
):
    """Load acquired MALDI spectra into SpatialData using a persistent Zarr cache.

    Intensities are summed over inclusive ±tol windows in one pass through the
    spectra. With backed=True, the table's X is a lazy Dask array. Keep the
    cache directory available for as long as any result references it.
    backed=False loads the extracted matrix into memory for NumPy workflows.

    By default the cache is written beside the imzML file with the suffix
    .goatpy_maldi.zarr. A matching cache is reused. Choose a different
    zarr_path when changing the source data, peaks, or tolerance.

    Parameters
    ----------
    imzml_path : str or pathlib.Path
        Source imzML file. Its matching IBD file must be beside it.
    peaks_path : str, pathlib.Path, or None
        CSV with the target m/z values. None uses the bundled peak list.
    zarr_path : str, pathlib.Path, or None
        Persistent extraction cache path.
    tol : float
        Inclusive mass tolerance in daltons on each side of a target peak.
    chunk_pixels : int
        Maximum number of spectra written in each matrix chunk.
    backed : bool
        Keep the intensity matrix Dask-backed, or load it into NumPy if False.

    Returns
    -------
    SpatialData
        Contains the maldi_adata table, centroids points, and pixels shapes.
        Each table row corresponds to one acquired spectrum.
    """
    from tempfile import TemporaryDirectory
    import dask.array as da
    import zarr

    source = Path(imzml_path).expanduser().resolve()
    ibd = source.with_suffix(".ibd")
    cache = (
        source.with_suffix(".goatpy_maldi.zarr")
        if zarr_path is None else Path(zarr_path).expanduser().resolve()
    )
    if cache in (source, ibd):
        raise ValueError("zarr_path must differ from the input files")
    peaks = np.asarray(
        rd_peaks_from_package() if peaks_path is None else rd_peaks(peaks_path),
        dtype=np.float64,
    )
    if peaks.ndim != 1 or not peaks.size or not np.isfinite(peaks).all():
        raise ValueError("Expected a nonempty list of finite m/z values")
    peaks.sort()
    tol = float(tol)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    if not isinstance(chunk_pixels, (int, np.integer)) or chunk_pixels < 1:
        raise ValueError("chunk_pixels must be a positive integer")

    sources = [_source_signature(source), _source_signature(ibd)]
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Publish only a completed cache. An extraction failure leaves no cache
        # at the requested path, and a concurrent writer cannot replace it.
        with TemporaryDirectory(prefix=".goatpy-", dir=cache.parent) as tmp:
            staged = Path(tmp) / "maldi.zarr"
            _extract_maldi_cache(source, ibd, staged, peaks, tol, int(chunk_pixels), sources)
            try:
                staged.rename(cache)
            except OSError:
                if not cache.is_dir():
                    raise

    root = zarr.open_group(str(cache), mode="r")
    if (
        not root.attrs.get("complete")
        or root.attrs.get("sources") != sources
        or root.attrs.get("tolerance_da") != tol
        or not np.array_equal(root["peaks"][:], peaks)
    ):
        raise ValueError(f"Cache {cache} differs from the requested data or settings; choose a different zarr_path")

    coords = root["coordinates"][:]
    xy = coords - coords.min(axis=0)
    ids = pd.Index(np.arange(len(coords)).astype(str))
    obs = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1],
        "full_x": coords[:, 0], "full_y": coords[:, 1],
        "MPI": root["MPI"][:],
        "instance_id": ids.to_numpy(),
        "region": pd.Categorical(["pixels"] * len(ids)),
    }, index=ids)
    var = pd.DataFrame(
        {"mz_original": peaks.astype(str)}, index=[f"mz-{peak}" for peak in peaks]
    )
    matrix = da.from_zarr(str(cache), component="X") if backed else root["X"][:]
    adata = AnnData(X=matrix, obs=obs, var=var, obsm={"spatial": xy})
    adata.uns.update({
        "maldi_path": str(source),
        "maldi_cache_path": str(cache),
        "maldi_disk_backed": bool(backed),
    })
    if root.attrs["maldi_pixel_um"] is not None:
        adata.uns["maldi_pixel_um"] = root.attrs["maldi_pixel_um"]

    centroids = obs[["x", "y", "instance_id"]].astype({"x": float, "y": float})
    shapes = centroids_to_pixel_squares(centroids)
    table = TableModel.parse(adata, region="pixels", region_key="region", instance_key="instance_id")
    return SpatialData(
        points={"centroids": PointsModel.parse(centroids)},
        shapes={"pixels": ShapesModel.parse(shapes, transformations={"global": Identity()})},
        tables={"maldi_adata": table},
    )


def glyco_spatialdata(imzml_path, peaks_path = None, tol = 0.1, pixel_size = 20, reduce_func = sum):
    """Load MALDI with the original eager, ion-image-based workflow.

    For new workflows, use :func:`load_maldi` to reuse a Zarr cache and keep
    the matrix lazy. This function remains available for existing workflows
    that expect intensity columns in the points element or a custom reducer.
    """

    # Load Peaks
    if peaks_path is None:
        peaks = rd_peaks_from_package()
    else:
        peaks = rd_peaks(peaks_path)

    peaks = sorted(peaks)

    # Load ImzML data
    getimg = partial(getimage, path=imzml_path, tol = tol, reduce_func = reduce_func)

    spectra_all = np.stack(
        parmap(getimg, peaks, 10),
        axis=-1
    )

    # Load Spatial Info
    p = ImzMLParser(imzml_path)
    coords = np.array(p.coordinates)[:, :2]  # (x, y)
    coords = coords - 1  # convert from 1-based to 0-based indexing
    

    # Create AnnData Object
    spectra_flat = np.array([spectra_all[y-1, x-1, :] for x, y in coords])
    anndata = ad.AnnData(spectra_flat.astype(np.float32, copy=False))
    anndata.var_names = np.array([str(pk) for pk in peaks])
    anndata.obs_names = np.array(list(map(str, range(len(coords)))))
    anndata.obs["full_x"] = coords[:, 0]
    anndata.obs["full_y"] = coords[:, 1]

    anndata.obs["x"] = anndata.obs["full_x"] - anndata.obs["full_x"].min() 
    anndata.obs["y"] = anndata.obs["full_y"] - anndata.obs["full_y"].min()
    

    anndata.obsm["spatial"] = np.column_stack([anndata.obs["x"], anndata.obs["y"]])


    # Calculate Total Ion Count (TIC)
    anndata.obs["MPI"] = np.ravel(anndata.X.sum(axis=1))

    
    # Create SpatialData Object
    coords = pd.DataFrame({
        "x": [c for c in anndata.obs["x"]],
        "y": [c for c in anndata.obs["y"]],
    })

    coords["instance_id"] = coords.index.astype(str)      # unique ID for each pixel
    coords["region"] = "pixels"                  # must exist for TableModel

    df = pd.concat(
        [
            coords.reset_index(drop=True),
            pd.DataFrame(anndata.X, columns=("mz-" + anndata.var.index))
        ],
        axis=1
    )

    
    points = PointsModel.parse(df)

    gdf = centroids_to_pixel_squares(df, x_col="x", y_col="y", pixel_size=1.0)  
    
    shapes = ShapesModel.parse(
                gdf[["instance_id", "geometry"]],
                transformations={"global": Identity()},
                )


    sdata = SpatialData(points={"centroids": points},
                        shapes={"pixels": shapes})


    var_df=pd.DataFrame(index=("mz-" + anndata.var.index))
    var_df["mz_original"] = anndata.var.index


    adata = AnnData(
        X=anndata.X,
        obs=coords,  # contains x, y, point_id, region
        var=var_df
    )

    adata.obs = pd.concat(
        [
            adata.obs.reset_index(drop=True),
            anndata.obs.drop(columns=["x", "y"]).iloc[:adata.n_obs].reset_index(drop=True)
        ],
        axis=1
    )

    coords = np.array(adata.obs[["x", "y"]])

    adata.obsm["spatial"] = coords
    adata.obs["instance_id"] = sdata["pixels"].index
    adata.obs["region"] = "pixels"
    adata.obs["region"].astype("category")



    table = TableModel.parse(
        adata,
        region="pixels",      # name of your PointsModel
        region_key="region",        # must exist in adata.obs
        instance_key="instance_id"     # unique per row
    )

    # --- 7. Add to SpatialData ---
    sdata.tables["maldi_adata"] = table
    sdata["maldi_adata"].uns["maldi_path"] = imzml_path
    return sdata


def centroids_to_pixel_squares(df, x_col="x", y_col="y", pixel_size=1.0):
    
    half = pixel_size / 2
    
    geometries = [
        box(x - half, y - half, x + half, y + half)
        for x, y in zip(df[x_col], df[y_col])
    ]
    
    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=geometries,
    )
    
    return gdf



def ihc_spatialdata(
    ihc_image_path,
    channel_names=None,
    image_key="ihc_image"
):
    """
    Generate a SpatialData object from a multichannel IHC TIFF/OME-TIFF image.

    Parameters
    ----------
    ihc_image_path : str
        Path to TIFF/OME-TIFF image.

    channel_names : list, optional
        Names of image channels.
        Example:
        ["sc_405", "CF_488", "CF_561", "DIC"]

    image_key : str
        Name of image key in SpatialData object.

    Returns
    -------
    SpatialData
    """

    try:
        # Read TIFF / OME-TIFF
        img = tiff.imread(ihc_image_path)

        print(f"Loaded image with shape: {img.shape}")

        # RGB image (Y, X, 3)
        if img.ndim == 3 and img.shape[-1] in [3, 4]:

            # Convert to channel-first (C, Y, X)
            image_cyx = np.transpose(img, (2, 0, 1))

            if channel_names is None:
                channel_names = [f"channel_{i}" for i in range(image_cyx.shape[0])]

        # Multichannel image already channel-first (C, Y, X)
        elif img.ndim == 3:

            image_cyx = img

            if channel_names is None:
                channel_names = [f"channel_{i}" for i in range(image_cyx.shape[0])]

        # Single-channel image
        elif img.ndim == 2:

            image_cyx = img[np.newaxis, :, :]

            if channel_names is None:
                channel_names = ["channel_0"]

        else:
            raise ValueError(
                f"Unsupported image dimensions: {img.shape}"
            )

        img_model = Image2DModel.parse(
            image_cyx,
            dims=("c", "y", "x"),
            c_coords=channel_names,
            transformations={"global": Identity()},
        )

        sdata = SpatialData(
            images={image_key: img_model}
        )

        print("Successfully generated SpatialData object")

        return sdata

    except Exception as e:
        raise RuntimeError(
            f"Failed to generate SpatialData object: {str(e)}"
        )