# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

import os
import sys
sys.path.insert(0, os.path.abspath('../src'))

# Mock hardware dependencies for documentation build
import unittest.mock as mock
MOCK_MODULES = [
    'fastruments',
    'fastruments.LfiberSwtich',
    'fastruments.Qontrol',
    'fastruments.SantecOPM150',
    'pyvisa',
    'pyvisa-py',
]
for mod_name in MOCK_MODULES:
    sys.modules[mod_name] = mock.MagicMock()

# -- Project information -----------------------------------------------------

project = 'calippo'
copyright = '2026, Andrea Crespi, Francesco Ceccarelli, Riccardo Albiero'
author = 'Andrea Crespi, Francesco Ceccarelli, Riccardo Albiero'

# The full version, including alpha/beta/rc tags
release = '0.1.0'
version = '0.1.0'

# -- General configuration ---------------------------------------------------

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.todo',
    'sphinx_copybutton',
    'myst_parser',
]

autosummary_generate = True
autodoc_typehints = 'description'
autodoc_typehints_description_target = 'documented'
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_use_param = True
napoleon_use_rtype = True

# Suppress duplicate object warnings
suppress_warnings = [
    'autosummary.*',
    'autodoc.duplicate_object',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# -- Options for HTML output -------------------------------------------------

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_logo = None
html_favicon = None

html_theme_options = {
    'navigation_depth': 4,
    'collapse_navigation': False,
    'sticky_navigation': True,
    'includehidden': True,
    'titles_only': False,
}

# -- Intersphinx configuration -----------------------------------------------

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'torch': ('https://docs.pytorch.org/docs/stable/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
}

# -- MyST Parser configuration -----------------------------------------------

myst_enable_extensions = [
    'colon_fence',
    'deflist',
    'dollarmath',
    'amsmath',
]

# -- Todo configuration ------------------------------------------------------

todo_include_todos = True

# -- Nitpicky mode -----------------------------------------------------------

nitpicky = True
nitpick_ignore = [
    ('py:class', 'torch.Tensor'),
    ('py:class', 'torch.nn.Module'),
    ('py:class', 'torch.nn.Parameter'),
    ('py:class', 'torch.device'),
    ('py:class', 'torch.dtype'),
    ('py:class', 'pathlib.Path'),
    ('py:class', 'numpy.ndarray'),
    ('py:class', 'matplotlib.figure.Figure'),
    ('py:class', 'typing.Callable'),
    ('py:class', 'typing.Literal'),
    ('py:class', 'typing.Optional'),
    ('py:class', 'dataclasses.dataclass'),
    # Math notation and common terms that get incorrectly cross-referenced
    ('py:class', 'N'),
    ('py:class', 'B'),
    ('py:class', 'shape'),
    ('py:class', 'optional'),
    ('py:class', 'rad/mA²'),
    ('py:class', 'rad/mA⁴'),
    ('py:class', 'rad'),
    ('py:class', 'mA'),
    ('py:class', 'W'),
    ('py:class', 'Hz'),
]