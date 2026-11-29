"""Locations of the data and of every intermediate artefact.

All scripts take their fixed inputs from here. Copy configs/paths.example.json to configs/paths.json and edit it,
or point the environment variable GO_PATHS to another JSON file. Entries that are not absolute are taken under
GO_WORK (default: <repository>/work, which is ignored by git). docs/PIPELINE.md says what each entry holds.
"""
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("GO_WORK", REPO / "work"))
_FILE = Path(os.environ["GO_PATHS"]) if os.environ.get("GO_PATHS") else REPO / "configs" / "paths.json"
if not _FILE.exists():
    _FILE = REPO / "configs" / "paths.example.json"
_CFG = {k: v for k, v in json.loads(_FILE.read_text()).items() if not k.startswith("_")}


def path(key):
    """Configured location `key` as a Path (relative entries are resolved under GO_WORK)."""
    if key not in _CFG:
        raise KeyError(f"{key} is not defined in {_FILE}")
    p = Path(_CFG[key])
    return p if p.is_absolute() else WORK / p


def resolve(value):
    """A path written in a run configuration: absolute, or relative to GO_WORK."""
    p = Path(value)
    return p if p.is_absolute() else WORK / p
