"""Verify a local, ordinary Git checkout before loading the PHerc1447 CPU comparator.

Use trusted Python, Git and dependencies. Never put the external checkout on
PYTHONPATH. No clone, fetch, installation, or invocation of the upstream CLI.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import uuid

PIN = "f167a1db886796084370361e2ea4011c3ff731ba"
TREE = "6260df00dde1af806105bd1a80bbe6b427795bd03d8eec9199c0c71f6f4e056f"
INDEX = "4a7a62bf3e4dee294e194a98a54619a06dff0ef52ff075aaf3566867b4e0ec31"
HASHES = {
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "move.py": "47a88de265b6a2e0e8204e1db32acdc6d377f3f48bf9d2e1b78126e02e0fa28e",
    "scan.py": "9672fe84e48db600437b22dea0b75809c42b85e9afeb3724c9e8b4f404a0d8b2",
    "scrolls.json": "9da0e29660957c64789dfa4f7d48255857d8020b4b732bfe05f7ac25abafae8f",
    "cli.py": "2ac54a4edddcbd557f2d25692e4ce6a105dcd63cfee054c456ca7b35902b87b9",
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _verified(root):
    git = shutil.which("git")
    _require(git and not Path(git).resolve().is_relative_to(root), "Need trusted Git outside checkout")
    dot = root / ".git"
    _require(dot.is_dir() and not dot.is_symlink() and not dot.is_junction(), "Need an ordinary Git checkout")
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_REPLACE_OBJECTS="1")

    def run(*args):
        # Plumbing only. Avoid status/diff and their configurable working-tree filters.
        proc = subprocess.run([git, "--no-optional-locks", "-c", "core.fsmonitor=false",
                               "-C", str(root), *args], env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=20)
        _require(proc.returncode == 0, "Git verification failed")
        return proc.stdout

    _require(run("rev-parse", "--verify", "HEAD").strip() == PIN.encode(), "Unexpected upstream HEAD")
    tree = run("ls-tree", "-rz", "--full-tree", PIN)
    _require(hashlib.sha256(tree).hexdigest() == TREE, "Unexpected upstream tree")
    index = run("ls-files", "--stage", "-z")
    _require(hashlib.sha256(index).hexdigest() == INDEX, "Unexpected staged files")
    entries = {}
    for item in tree.rstrip(b"\0").split(b"\0"):
        info, name = item.split(b"\t", 1)
        entries[name.decode("ascii")] = info.split()[-1]
    found = set()
    for directory, folders, files in os.walk(root):
        parent = Path(directory)
        if parent == root:
            folders.remove(".git")
        for name in folders + files:
            path = parent/name
            _require(not path.is_symlink() and not path.is_junction(), "Unexpected link")
        for name in files:
            path = parent/name
            mode = path.stat().st_mode
            _require(stat.S_ISREG(mode) and (os.name == "nt" or not mode & stat.S_IXUSR),
                     "Unexpected working-tree mode")
            found.add(path.relative_to(root).as_posix())
    _require(found == set(entries), "Missing or unexpected working-tree files")
    ids = run("hash-object", "--no-filters", "--", *entries).splitlines()
    for name, actual in zip(entries, ids, strict=True):
        if actual == entries[name]:
            continue
        # Also accept a Windows-style checkout of tracked LF text.
        _require(Path(name).suffix not in (".jpg", ".png"), "Modified upstream binary")
        body = (root/name).read_bytes().replace(b"\r\n", b"\n")
        blob = b"blob " + str(len(body)).encode() + b"\0" + body
        _require(hashlib.sha1(blob).hexdigest().encode() == entries[name], "Modified upstream text")
    data = {}
    for name, expected in HASHES.items():
        raw = (root/"scrollread"/name).read_bytes().replace(b"\r\n", b"\n")
        _require(hashlib.sha256(raw).hexdigest() == expected, "Source checksum failed: " + name)
        data[name] = raw
    return data


def import_pinned(checkout: Path):
    """Return (move, scan) from verified bytes, without consulting upstream loaders."""
    root = Path(checkout).resolve(strict=True)
    data = _verified(root)
    name = "_verified_scrollread_" + uuid.uuid4().hex
    loaded = []

    def build(suffix, filename):
        key = name + suffix
        path = str(root / "scrollread" / filename)
        spec = importlib.util.spec_from_loader(key, loader=None, origin=path, is_package=not suffix)
        module = importlib.util.module_from_spec(spec)
        module.__file__ = path
        if not suffix:
            module.__path__ = []  # no disk lookup, not even for .pyc or native extensions
        sys.modules[key] = module
        loaded.append(key)
        exec(compile(data[filename], path, "exec", dont_inherit=True), module.__dict__)
        return module

    try:
        package = build("", "__init__.py")
        package.scan = build(".scan", "scan.py")
        package.move = build(".move", "move.py")
        _require(package.move.Files is package.scan.Files and package.move.Line is package.scan.Line,
                 "Relative imports did not resolve to the checked scan module")
        return package.move, package.scan
    except BaseException:
        for key in loaded:
            sys.modules.pop(key, None)
        raise
