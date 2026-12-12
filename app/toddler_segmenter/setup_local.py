"""Prepare a local installation of the Toddler Activity Recognition app.

Called by ``app/launch.py`` and ``app/segment_files.py`` before they start:

* checks that the Python packages are installed;
* checks that every weight file listed in ``weights/manifest.json`` is present; if the weights
  have not been unpacked (or only partly), unpacks the archives (``weights/*-partN-of-M.zip``)
  into ``weights/``. Once the files are in place nothing is unpacked again, and the archives can
  be deleted;
* clones the HARNet5 architecture code (OxWearables/ssl-wearables, pinned commit) into
  ``third_party/ssl-wearables`` if it is missing and git is available.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable

SSL_WEARABLES_URL = "https://github.com/OxWearables/ssl-wearables"
SSL_WEARABLES_COMMIT = "150550ea5d41800229c95e36f88f5bf0d2e7cf04"
REQUIRED = {"torch": "torch", "numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "h5py": "h5py",
            "streamlit": "streamlit", "plotly": "plotly"}
OPTIONAL = {"pygt3x": "pygt3x (.gt3x files)", "openpyxl": "openpyxl (.xlsx files)", "xlrd": "xlrd (.xls files)"}
PART = re.compile(r"^(?P<stem>.+)-part(?P<index>\d+)-of-(?P<count>\d+)\.zip$", re.IGNORECASE)

Log = Callable[[str], None]


def missing_packages() -> tuple[list[str], list[str]]:
    """(required, optional) packages that are not installed."""
    required = [pip for module, pip in REQUIRED.items() if importlib.util.find_spec(module) is None]
    optional = [text for module, text in OPTIONAL.items() if importlib.util.find_spec(module) is None]
    return required, optional


def _safe_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = []
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts or ":" in info.filename:
            raise ValueError(f"{archive.filename}: unsafe path in archive: {info.filename}")
        members.append(info)
    return members


def missing_weight_files(weights: Path) -> list[str] | None:
    """Files listed in weights/manifest.json that are not in the folder (None without a manifest)."""
    weights = Path(weights)
    try:
        manifest = json.loads((weights / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entries = [entry for fold in manifest.get("folds", []) for entry in fold.values() if isinstance(entry, dict)]
    if isinstance(manifest.get("monoselfpab"), dict):
        entries.append(manifest["monoselfpab"])
    return [entry["file"] for entry in entries if "file" in entry and not (weights / entry["file"]).is_file()]


def unpack_weight_archives(weights: Path, log: Log = print) -> bool:
    """Unpack weights/*-partN-of-M.zip (or a single weights zip) if needed; True if the weights are ready."""
    weights = Path(weights)
    missing = missing_weight_files(weights)
    if missing == []:
        return True
    archives = sorted(weights.glob("*.zip"))
    if not archives:
        if missing:
            log(f"Weights: {len(missing)} of the files listed in manifest.json are missing from {weights} "
                f"(for example {missing[0]}). Unzip all parts of the weight archive directly into this folder.")
        else:
            nested = sorted(weights.glob("*/manifest.json"))
            if nested:
                log(f"Weights: manifest.json is in {nested[0].parent}, one folder too deep. Move the contents "
                    f"of the unzipped folder(s) up into {weights}.")
        return False
    sets: dict[str, dict[int, Path]] = {}
    counts: dict[str, int] = {}
    for path in archives:
        match = PART.match(path.name)
        stem, index, count = (match["stem"], int(match["index"]), int(match["count"])) if match else (path.stem, 1, 1)
        sets.setdefault(stem, {})[index] = path
        counts[stem] = count
    complete = [s for s in sets if sorted(sets[s]) == list(range(1, counts[s] + 1))]
    if not complete:
        for stem, parts in sets.items():
            missing = sorted(set(range(1, counts[stem] + 1)) - set(parts))
            log(f"Weights: parts {missing} of {stem} are missing in {weights}.")
        return False
    stem = sorted(complete)[-1]
    what = "the missing files" if missing else f"{counts[stem]} archive(s)"
    log(f"Weights: unpacking {what} of {stem} into {weights} (only needed once)...")
    for index in sorted(sets[stem]):
        with zipfile.ZipFile(sets[stem][index]) as archive:
            members = [m for m in _safe_members(archive) if not m.filename.endswith("README_WEIGHTS.txt")
                       and not (m.is_dir() or (weights / m.filename).is_file())]
            archive.extractall(weights, members)
    missing = missing_weight_files(weights)
    if missing is None:
        log("Weights: the archives did not contain manifest.json.")
        return False
    if missing:
        log(f"Weights: {len(missing)} files listed in manifest.json are not in the archives (for example {missing[0]}).")
        return False
    log("Weights: ready. The zip files are no longer needed and can be deleted "
        "(the app checks every file's SHA-256 when it loads the models).")
    return True


def fetch_upstream(upstream: Path, log: Log = print) -> bool:
    """Clone ssl-wearables at the pinned commit if it is missing; True if the code is in place."""
    upstream = Path(upstream)
    if (upstream / "sslearning").exists():
        return True
    git = shutil.which("git")
    if git is None:
        log(f"HARNet5 code: not found in {upstream}, and git is not installed. Clone {SSL_WEARABLES_URL} "
            f"there and check out commit {SSL_WEARABLES_COMMIT} (see app/README.md).")
        return False
    if upstream.exists() and any(upstream.iterdir()):
        log(f"HARNet5 code: {upstream} exists but has no sslearning/ folder; remove it and start again.")
        return False
    log(f"HARNet5 code: cloning {SSL_WEARABLES_URL} into {upstream} (first start only)...")
    try:
        subprocess.run([git, "clone", "--quiet", SSL_WEARABLES_URL, str(upstream)], check=True)
        subprocess.run([git, "-C", str(upstream), "checkout", "--quiet", SSL_WEARABLES_COMMIT], check=True)
    except subprocess.CalledProcessError as error:
        log(f"HARNet5 code: git failed ({error}); clone it by hand as described in app/README.md.")
        return False
    return (upstream / "sslearning").exists()


def prepare(weights: Path, upstream: Path, log: Log = print) -> dict[str, bool]:
    required, optional = missing_packages()
    if required:
        log("Missing Python packages: " + ", ".join(required) +
            ".\n  Install them with:  pip install -r requirements.txt -r app/requirements.txt")
    if optional:
        log("Optional packages not installed: " + ", ".join(optional) + ".")
    return {
        "packages": not required,
        "weights": unpack_weight_archives(weights, log),
        "upstream": fetch_upstream(upstream, log),
    }
