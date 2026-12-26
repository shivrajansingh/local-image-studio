import os
from typing import Optional
from urllib.parse import urlparse

from modules.studio import (
    apply_mirror,
    is_safe_filename,
    resolve_mirror_url,
    safe_join,
    validate_download_url,
)


def download_target_path(model_dir: str, url: str, file_name: Optional[str] = None) -> str:
    """Resolve and validate the local target for a model download."""
    url = validate_download_url(url)
    if not file_name:
        file_name = os.path.basename(urlparse(url).path)
    if not is_safe_filename(file_name):
        raise ValueError(f"Unsafe download file name: {file_name!r}")
    return safe_join(model_dir, file_name)


def load_file_from_url(
        url: str,
        *,
        model_dir: str,
        progress: bool = True,
        file_name: Optional[str] = None,
) -> str:
    """Download a file from `url` into `model_dir`, using the file present if possible.

    The URL must be http(s) without embedded credentials and the target name must
    be a plain file name inside `model_dir`. Downloads are written to a temporary
    ``.part`` file and atomically moved into place so interrupted transfers never
    leave a corrupt file that later looks cached.

    Returns the path to the downloaded file.
    """
    mirror = resolve_mirror_url(os.environ.get("HF_MIRROR"))
    url = apply_mirror(url, mirror)
    os.makedirs(model_dir, exist_ok=True)
    cached_file = download_target_path(model_dir, url, file_name)
    if not os.path.exists(cached_file):
        print(f'Downloading: "{url}" to {cached_file}\n')
        from torch.hub import download_url_to_file
        partial_file = cached_file + ".part"
        try:
            download_url_to_file(url, partial_file, progress=progress)
            os.replace(partial_file, cached_file)
        finally:
            if os.path.exists(partial_file):
                try:
                    os.remove(partial_file)
                except OSError:
                    pass
    return cached_file
