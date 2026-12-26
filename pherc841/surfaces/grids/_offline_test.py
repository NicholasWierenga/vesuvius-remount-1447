"""Locate optional offline registration records without using the network."""
import os
from pathlib import Path

import pytest


def helpers():
    explicit = os.environ.get("PHERC841_HELPER_DIR")
    if explicit:
        folder = Path(explicit).expanduser()
        if not all((folder/name).is_file() for name in ("pair841.py", "controls841.py")):
            pytest.fail("PHERC841_HELPER_DIR is missing pair841.py or controls841.py")
        return folder
    combined = Path(__file__).resolve().parents[2]
    shared = os.environ.get("PHERC841_CACHE",Path.cwd()/"cache"/"pherc841")
    folder = combined / "assessment"
    if not shared or not (Path(shared).expanduser() / "records" / "map_transform.json").is_file():
        pytest.skip("Optional integration requires prepared registration records")
    if not all((folder/name).is_file() for name in ("pair841.py", "controls841.py")):
        pytest.skip("Set PHERC841_HELPER_DIR to the registration helper folder")
    return folder
