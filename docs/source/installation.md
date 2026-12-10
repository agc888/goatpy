# Installation

## Requirements

- Python 3.12 or later
- A conda environment is strongly recommended due to the number of spatial biology dependencies

## Recommended: conda environment

Download the [`environment.yml`](https://github.com/agc888/goatpy/blob/main/environment.yml) file and run:

```bash
conda env create -f environment.yml
conda activate goatpy-v12
pip install goatpy
```

For development, run `python -m pip install -e ".[dev]"` from your checkout after activating the environment.

## PyPI

The base install includes napari with PyQt6:

```bash
pip install goatpy
```

For additional image-reading support, install the napari extra:

```bash
pip install "goatpy[napari]"
```

## From source (latest development version)

```bash
pip install git+https://github.com/agc888/goatpy.git
```

## Optional dependencies

| Extra | What it adds |
|-------|-------------|
| `napari` | Additional TIFF slide support via tiffslide |
| `docs` | Sphinx documentation build dependencies |
| `dev` | Testing, linting, and formatting tools |

## WSI support (SVS, NDPI, CZI files)

Whole-slide image formats require openslide:

```bash
conda install -c conda-forge openslide openslide-python
```
