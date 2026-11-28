"""Download datasets from public links and extract them."""

import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from . import ROOT

DATA_DIR = ROOT / "data"


def download(url, filename, dest_dir=DATA_DIR, timeout=60):
    """Download url to dest_dir/filename, skipping files already present."""
    dest = Path(dest_dir) / filename
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / (dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f)
    part.rename(dest)  # only a complete download gets the final name
    return dest


def extract(archive, dest_dir=None):
    """Extract a zip or tar archive and return the output directory."""
    archive = Path(archive)
    dest = Path(dest_dir) if dest_dir else archive.parent / archive.name.split(".")[0]
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
    else:
        raise ValueError(f"Not a zip or tar archive: {archive}")
    return dest
