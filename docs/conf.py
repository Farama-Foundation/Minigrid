# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))

# -- Project information -----------------------------------------------------
from __future__ import annotations

import os
import sys

import minigrid

project = "Minigrid"
copyright = "2026 Farama Foundation"
author = "Farama Foundation"

# The full version, including alpha/beta/rc tags
release = minigrid.__version__

sys.path.insert(0, os.path.abspath("../.."))

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    "sphinx.ext.githubpages",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_github_changelog",
    "sphinx_sitemap",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["README.md"]

# Napoleon settings
napoleon_use_ivar = True
napoleon_use_admonition_for_references = True
# See https://github.com/sphinx-doc/sphinx/issues/9119
napoleon_custom_sections = [("Returns", "params_style")]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "celshast"
html_title = "Minigrid Documentation"
html_baseurl = "https://minigrid.farama.org/"
html_copy_source = False
html_favicon = "_static/img/minigrid-favicon.svg"
html_theme_options = {
    "light_logo": "img/minigrid.svg",
    "dark_logo": "img/minigrid-white.svg",
    "image": "img/minigrid-github.png",
    "description": "Minigrid contains simple and easily configurable grid world environments to conduct Reinforcement Learning research. This library was previously known as gym-minigrid.",
    "gtag": "G-FBXJQQLXKD",
    "versioning": True,
    "source_repository": "https://github.com/Farama-Foundation/Minigrid/",
    "source_branch": "main",
    "source_directory": "docs/",
}

html_static_path = ["_static"]
# Files copied verbatim to the build root (robots.txt, llms.txt)
html_extra_path = ["_extra"]

# Sitemap (sphinx-sitemap), always listing the root (latest release) URLs.
# `site_url` needs the trailing slash as sphinx-sitemap concatenates it with the page link.
site_url = html_baseurl.rstrip("/") + "/"
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    "404/",
    "search/",
    "genindex/",
    "py-modindex/",
    "_modules/*",
]

# Markdown version of each page (sphinx-markdown-builder, `-b markdown`), for LLMs and agents
# Links between pages are relative, so they stay within the same docs version
markdown_uri_doc_suffix = ".md"

html_css_files = []

# -- Generate Changelog -------------------------------------------------

sphinx_github_changelog_token = os.environ.get("SPHINX_GITHUB_CHANGELOG_TOKEN")


# `viewcode` skips data-only modules in the module index, so add constants manually.
def _add_constants_to_modules_index(app, pagename, templatename, context, doctree):
    """Inject `minigrid.core.constants` into the viewcode modules index."""
    if pagename != "_modules/index":
        return

    body = context.get("body", "")
    if "minigrid/core/constants/" in body:
        return

    entry = '<li><a href="minigrid/core/constants/">minigrid.core.constants</a></li>'
    marker = "</ul>"
    if marker in body:
        context["body"] = body.replace(marker, f"{entry}\n{marker}", 1)


def add_agent_links(app, pagename, templatename, context, doctree):
    """Fix the canonical URL and advertise each page's markdown version.

    Sphinx builds ``pageurl`` (used for ``rel="canonical"`` and ``og:url``) as
    ``pagename + ".html"`` even with the ``dirhtml`` builder, which produces a URL
    that 404s (``api/env.html`` rather than ``api/env/``). The canonical URL always
    uses the root (latest release) site, so versioned copies point to the latest docs.
    """
    if app.builder.name != "dirhtml":
        return

    context["pageurl"] = (
        f"{app.config.html_baseurl.rstrip('/')}/{app.builder.get_target_uri(pagename)}"
    )

    # The markdown builder writes ``<pagename>.md``, see the docs workflows
    if pagename in app.env.found_docs:
        md_href = context["pathto"](f"{pagename}.md", 1)
        context["metatags"] = (
            context.get("metatags", "")
            + f'\n<link rel="alternate" type="text/markdown" href="{md_href}" />'
        )


def setup(app):
    app.connect("html-page-context", _add_constants_to_modules_index)
    app.connect("html-page-context", add_agent_links)


# -- Link check (`python docs/_scripts/linkcheck.py`) ---------------------------

linkcheck_timeout = 30
linkcheck_retries = 2
# GitHub renders line and heading anchors with JavaScript, so they can't be checked
linkcheck_anchors_ignore_for_url = [r"https://github\.com/"]
# These sites block automated requests (403 or dropped connections), though the pages exist
linkcheck_ignore = [
    r"https://openreview\.net/",
    r"https://www\.sciencedirect\.com/",
]
