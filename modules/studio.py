"""Pure, dependency-light helpers for Local Image Studio.

This module intentionally avoids importing torch, transformers or modules.config
so it can be used by the offline self-test, unit tests and CLI argument
validation without a GPU or model weights.
"""

import json
import ntpath
import os
import random
import re
from urllib.parse import urlparse

from modules import sdxl_styles
from modules.flags import Performance

DEFAULT_MIRROR = "https://huggingface.co"
MIRROR_HOST_PREFIX = "https://huggingface.co"

OUTPUT_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
}

MODEL_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".fooocus.patch")
EXPANSION_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)

MIN_SIDE = 64
MAX_SIDE = 4096
SIDE_MULTIPLE = 8

MAX_SEED = 2**32 - 1

PRESET_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse a resolution such as ``1152*896``, ``1152x896`` or ``1152 896``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Resolution must be a non-empty string like '1152*896'.")
    parts = [p for p in re.split(r"[xX*×,\s]+", value.strip().lower()) if p]
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{value}'. Expected '<width>*<height>', e.g. '1152*896'.")
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"Invalid resolution '{value}'. Width and height must be integers.") from None
    for label, side in (("width", width), ("height", height)):
        if side < MIN_SIDE or side > MAX_SIDE:
            raise ValueError(f"Invalid resolution '{value}': {label} must be between {MIN_SIDE} and {MAX_SIDE}.")
        if side % SIDE_MULTIPLE != 0:
            raise ValueError(f"Invalid resolution '{value}': {label} must be a multiple of {SIDE_MULTIPLE}.")
    return width, height


def format_resolution(width: int, height: int) -> str:
    return f"{width}*{height}"


def normalize_seed(seed, rng: random.Random | None = None) -> int:
    """Validate a user supplied seed or generate a random one in [0, 2**32 - 1]."""
    if seed is None:
        return (rng or random).randint(0, MAX_SEED)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer.")
    if seed < 0 or seed > MAX_SEED:
        raise ValueError(f"Seed must be between 0 and {MAX_SEED}.")
    return seed


def normalize_output_path(output_path: str, cwd: str | None = None) -> tuple[str, str]:
    """Resolve an output file path and return ``(absolute_path, PIL_format)``.

    A missing extension defaults to ``.png``. Unsupported extensions raise
    ``ValueError`` instead of silently producing a mislabeled file.
    """
    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("Output path must be a non-empty string.")
    path = os.path.expanduser(output_path.strip())
    base = cwd or os.getcwd()
    if not os.path.isabs(path):
        path = os.path.join(base, path)
    path = os.path.abspath(path)
    if os.path.isdir(path):
        raise ValueError(f"Output path '{path}' is a directory; specify a file name.")
    _, ext = os.path.splitext(path)
    if ext == "":
        ext = ".png"
        path = path + ext
    pil_format = OUTPUT_FORMATS.get(ext.lower())
    if pil_format is None:
        supported = ", ".join(sorted(OUTPUT_FORMATS))
        raise ValueError(f"Unsupported output extension '{ext}'. Supported: {supported}.")
    return path, pil_format


def is_safe_filename(name: str) -> bool:
    """Return True when ``name`` is a single, plain file name (no path parts)."""
    if not isinstance(name, str) or not name or name in (".", ".."):
        return False
    if any(ch in name for ch in ("/", "\\", "\x00")) or any(ord(ch) < 32 for ch in name):
        return False
    if ntpath.splitdrive(name)[0] or ":" in name:
        return False
    return name.strip() == name and len(name) <= 255


def safe_join(base_dir: str, relative_path: str) -> str:
    """Join ``relative_path`` onto ``base_dir`` and refuse to escape ``base_dir``.

    Absolute paths, drive-qualified paths, ``..`` components and NUL/control
    characters raise ``ValueError``. Sub-directories are allowed.
    """
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("Path must be a non-empty relative path.")
    if "\x00" in relative_path or any(ord(ch) < 32 for ch in relative_path):
        raise ValueError("Path contains control characters.")
    if ntpath.splitdrive(relative_path)[0] or relative_path.startswith(("/", "\\")):
        raise ValueError(f"Path must be relative: {relative_path!r}")
    parts = [p for p in relative_path.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Path traversal is not allowed: {relative_path!r}")
    base_real = os.path.realpath(os.path.abspath(base_dir))
    candidate = os.path.realpath(os.path.join(base_real, *parts))
    try:
        inside = os.path.commonpath([base_real, candidate]) == base_real
    except ValueError:
        inside = False
    if not inside or candidate == base_real:
        raise ValueError(f"Path escapes its base directory: {relative_path!r}")
    return candidate


def is_valid_preset_name(name: str) -> bool:
    return isinstance(name, str) and bool(PRESET_NAME_PATTERN.match(name))


def validate_download_url(url: str) -> str:
    """Validate that a model download URL is a plain http(s) URL with no credentials."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Download URL must be a non-empty string.")
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Unsupported download URL scheme '{parsed.scheme}'. Only http and https are allowed.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("Download URL is missing a host name.")
    if parsed.username or parsed.password:
        raise ValueError("Download URLs must not embed credentials.")
    return url


def resolve_mirror_url(value: str | None = None) -> str:
    """Validate and normalize the Hugging Face mirror base URL."""
    if value is None or str(value).strip() == "":
        return DEFAULT_MIRROR
    candidate = validate_download_url(str(value).strip()).rstrip("/")
    parsed = urlparse(candidate)
    if parsed.query or parsed.fragment or parsed.path != "":
        raise ValueError("Mirror URL must be a base URL without path, query or fragment (e.g. https://hf-mirror.com).")
    return candidate


def apply_mirror(url: str, mirror: str | None = None) -> str:
    url = validate_download_url(url)
    mirror = resolve_mirror_url(mirror)
    if url.startswith(MIRROR_HOST_PREFIX + "/") or url == MIRROR_HOST_PREFIX:
        return mirror + url[len(MIRROR_HOST_PREFIX):]
    return url


def resolve_style_name(name: str | None, rng: random.Random | None = None) -> str | None:
    """Resolve a user supplied style name, including the 'random' shortcut."""
    if name is None:
        return None
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Style name must be a non-empty string.")
    name = name.strip()
    if name in ("random", sdxl_styles.random_style_name):
        return (rng or random).choice(sorted(sdxl_styles.styles.keys()))
    if name == sdxl_styles.fooocus_expansion:
        return name
    if name == "None":
        return None
    if name not in sdxl_styles.styles:
        raise ValueError(f"Unknown style '{name}'. Run with --list-styles to see available styles.")
    return name


def list_style_names() -> list[str]:
    return sorted(sdxl_styles.styles.keys())


def _remove_empty(items: list[str], default: str) -> list[str]:
    items = [x for x in items if x != ""]
    if len(items) == 0 and default is not None:
        return [default]
    return items


def compose_prompt_workloads(
    prompt: str,
    negative_prompt: str = "",
    style_name: str | None = None,
    expansion_text: str | None = None,
) -> dict:
    """Build positive/negative prompt lists the same way the pipeline expects.

    Returns a dict with ``positive``, ``negative``, ``pool_top_k`` and the
    resolved ``style``. ``expansion_text`` is appended to the positive list
    after ``pool_top_k`` is computed so it is encoded but not pooled.
    """
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")
    if not isinstance(negative_prompt, str):
        raise ValueError("Negative prompt must be a string.")
    if style_name in ("", "None", sdxl_styles.fooocus_expansion):
        style_name = None
    elif style_name is not None and style_name not in sdxl_styles.styles:
        raise ValueError(f"Unknown style '{style_name}'. Run with --list-styles to see available styles.")

    positive: list[str] = []
    negative: list[str] = []
    if style_name is not None:
        p, n, _ = sdxl_styles.apply_style(style_name, positive=prompt)
        positive = positive + p
        negative = negative + n
    if len(positive) == 0:
        positive = [prompt]
    negative.append(negative_prompt)

    positive = _remove_empty(positive, default=prompt)
    negative = _remove_empty(negative, default=negative_prompt)

    pool_top_k = len(positive)
    if expansion_text:
        positive = positive + [expansion_text]

    return {
        "positive": positive,
        "negative": negative,
        "pool_top_k": pool_top_k,
        "style": style_name,
    }


def expansion_weights_present(expansion_dir: str) -> bool:
    """Return True when prompt-expansion model weights exist in ``expansion_dir``."""
    if not expansion_dir or not os.path.isdir(expansion_dir):
        return False
    for name in EXPANSION_WEIGHT_FILES:
        candidate = os.path.join(expansion_dir, name)
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return True
    return False


def find_model_files(folders, extensions=MODEL_EXTENSIONS) -> list[str]:
    """List model files (relative to each folder) without importing modules.config."""
    if isinstance(folders, str):
        folders = [folders]
    found: list[str] = []
    for folder in folders or []:
        if not folder or not os.path.isdir(folder):
            continue
        for root, _, files in os.walk(folder):
            for filename in sorted(files, key=str.casefold):
                if os.path.splitext(filename)[1].lower() in extensions:
                    rel = os.path.relpath(os.path.join(root, filename), folder).replace(os.sep, "/")
                    if rel not in found:
                        found.append(rel)
    return sorted(found, key=str.casefold)


def validate_preset_data(data: dict, source: str = "preset") -> list[str]:
    """Validate one preset/config dictionary; returns a list of human readable errors."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return [f"{source}: top-level JSON value must be an object"]

    model = data.get("default_model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        errors.append(f"{source}: 'default_model' must be a non-empty string")

    styles = data.get("default_styles")
    if styles is not None:
        if not isinstance(styles, list) or not all(isinstance(s, str) for s in styles):
            errors.append(f"{source}: 'default_styles' must be a list of strings")
        else:
            legal = set(sdxl_styles.legal_style_names)
            for style in styles:
                if style not in legal:
                    errors.append(f"{source}: unknown style '{style}' in 'default_styles'")

    ratio = data.get("default_aspect_ratio")
    if ratio is not None:
        try:
            parse_resolution(ratio)
        except ValueError as exc:
            errors.append(f"{source}: {exc}")

    performance = data.get("default_performance")
    if performance is not None and performance not in Performance.values():
        errors.append(f"{source}: unknown performance preset '{performance}'")

    downloads = data.get("checkpoint_downloads")
    if downloads is not None:
        if not isinstance(downloads, dict):
            errors.append(f"{source}: 'checkpoint_downloads' must be an object")
        else:
            for name, url in downloads.items():
                if not is_safe_filename(str(name)):
                    errors.append(f"{source}: unsafe checkpoint file name '{name}'")
                try:
                    validate_download_url(url)
                except ValueError as exc:
                    errors.append(f"{source}: checkpoint_downloads['{name}']: {exc}")
    return errors


def load_preset_files(presets_dir: str) -> tuple[dict[str, dict], list[str]]:
    """Load and validate every ``*.json`` preset in ``presets_dir``."""
    presets: dict[str, dict] = {}
    errors: list[str] = []
    if not os.path.isdir(presets_dir):
        return presets, [f"Presets directory not found: {presets_dir}"]
    for filename in sorted(os.listdir(presets_dir), key=str.casefold):
        if not filename.endswith(".json"):
            continue
        name = filename[: -len(".json")]
        path = os.path.join(presets_dir, filename)
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            errors.append(f"{filename}: failed to parse JSON ({exc})")
            continue
        errors.extend(validate_preset_data(data, source=filename))
        presets[name] = data
    return presets, errors
