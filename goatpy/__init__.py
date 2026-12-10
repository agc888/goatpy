"""
goatpy — spatial data utilities for MALDI & pseudo-image generation.
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

from .io import glyco_spatialdata, ihc_spatialdata, load_maldi
from .pseudo_image import Add_Pseudo_Image
from .landmark_alignment import align_image_using_landmarks, launch_landmark_gui
from .graphpca_mod import graphpca_spatialdata, kneighbors_graph_spatial, get_kmean_clusters
from .auto_align import align_spatialdata, load_and_align
from .preprocessing import normalize_spatialdata
from .he_image import he_spatialdata, add_annotations
from .annotation import annotations_to_pixels
from .filter import filter_spatialdata
from .tools import annotate_glycans, merge_spatialdata,spatial_autocorrelation, extract_channel_intensity
from .bin import bin_and_align, bin_imzml
from .plotting import check_batch, plot_spectrum, plot_spectra_comparison
from .batch_correction import batch_correction
from .analysis_gui import launch_goatpy_gui 
from .sopa_segmentation import make_gp_image_patches, add_n_cells_per_pixel, add_pyramid, tissue_mask, add_fullres_to_sdata, pixels_to_cells
from .calibration import calibrate_imzml_file
from .deconvolution import deconvolve_maldi_to_cells, run_decon_PCA, compare_models, compare_morphology_clusters, plot_pixel_pies, evaluate_deconvolution, plot_model_comparison
from .spatialdata_helper import save_element

__all__ = [
    "Add_Pseudo_Image",
    "he_spatialdata",
    "glyco_spatialdata",
    "graphpca_spatialdata",
    "kneighbors_graph_spatial",
    "get_kmean_clusters",
    "align_image_using_landmarks",
    "launch_landmark_gui",
    "load_and_align",
    "load_maldi",
    "align_spatialdata",
    "normalize_spatialdata",
    "add_annotations",
    "filter_spatialdata",
    "annotate_glycans",
    "merge_spatialdata",
    "bin_and_align",
    "bin_imzml",
    "check_batch",
    "plot_spectrum",
    "plot_spectra_comparison",
    "batch_correction",
    "ihc_spatialdata",
    "annotations_to_pixels",
    "launch_goatpy_gui",
    "make_gp_image_patches",
    "spatial_autocorrelation",
    "add_n_cells_per_pixel",
    "calibrate_imzml_file",
    "add_pyramid",
    "tissue_mask",
    "add_fullres_to_sdata",
    "pixels_to_cells",
    "deconvolve_maldi_to_cells", 
    "run_decon_PCA",
    "compare_models",
    "compare_morphology_clusters",
    "plot_pixel_pies",
    "evaluate_deconvolution", 
    "plot_model_comparison",
    "save_element",
    "extract_channel_intensity"
]

try:
    __version__ = _version("goatpy")
except _PackageNotFoundError:
    __version__ = "0+unknown"
