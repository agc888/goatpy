import os
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, os.path.abspath('../..'))

project = 'goatpy'
copyright = '2025, Andrew Causer'
author = 'Andrew Causer'
repo_root = Path(__file__).resolve().parents[2]
with (repo_root / "pyproject.toml").open("rb") as metadata:
    release = tomllib.load(metadata)["project"]["version"]

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'myst_parser',
    'autoapi.extension',
    'nbsphinx',
    "sphinx_design",
    "sphinx_copybutton",
]

autoapi_dirs = ['../../goatpy']
autoapi_type = 'python'
autoapi_add_toctree_entry = False
autoapi_options = [
    'members',
    'undoc-members',
    'show-inheritance',
    'show-module-summary',
]
autoapi_ignore = ['*registration.py', '*tests*']

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True

autosummary_generate = True

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable', None),
    'pandas': ('https://pandas.pydata.org/docs', None),
    'anndata': ('https://anndata.readthedocs.io/en/latest', None),
    'spatialdata': ('https://spatialdata.scverse.org/en/latest', None),
}

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

html_theme = "sphinx_book_theme"

html_theme_options = {
    "repository_url": "https://github.com/agc888/goatpy",
    "repository_branch": "main",
    "path_to_docs": "docs/source",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "use_download_button": True,
    "use_fullscreen_button": True,
    "home_page_in_toc": True,
    "show_navbar_depth": 2,
    "toc_title": "Contents",
    "navbar_end": [],
    "logo": {
        "image_light": "_static/logo.png",
        "image_dark": "_static/logo.png",
    },
}

html_context = {
    "github_user": "agc888",
    "github_repo": "goatpy",
    "github_version": "main",
    "doc_path": "docs/source",   # note: pydata wants doc_path without leading/trailing slashes
}

html_static_path = ['_static']
html_show_sourcelink = True

source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

nbsphinx_execute = 'never'