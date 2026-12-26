"""Brand and version metadata for Local Image Studio."""

import fooocus_version

APP_NAME = "Local Image Studio"
VERSION = "1.0.0"
DESCRIPTION = "Programmatic SDXL image generation toolkit with a small CLI and Python API."

UPSTREAM_NAME = "Fooocus"
UPSTREAM_URL = "https://github.com/lllyasviel/Fooocus"
UPSTREAM_VERSION = fooocus_version.version

__all__ = [
    "APP_NAME",
    "VERSION",
    "DESCRIPTION",
    "UPSTREAM_NAME",
    "UPSTREAM_URL",
    "UPSTREAM_VERSION",
]
