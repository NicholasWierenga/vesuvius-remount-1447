"""Build the fixed PHerc1447 metadata and inventory. No shard bodies are requested.

From the release directory:
  python prepare.py --work WORK --fetch
  python prepare.py --work WORK --from-cache RECORDING_ROOT
  python prepare.py --work WORK   # verify existing local files only

RECORDING_ROOT must contain sourceaudit/ and inventory/PHerc1447/. Only the
18 original metadata records and six XML listings are read from that root.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from xml.etree import ElementTree as ET

SITE = "PHerc1447"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
VOLUMES = {
    "main": "20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
    "second": "20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr",
}
CHARGE = 364792
SOURCES_SHA256 = "6cbf2a2d9b28311f81ba96a8e2f46f7c304319830ab061180db71f90bb56781e"
CATALOG_SHA256 = "a958a877716ad7a523a7ad7f0e31d262f553c5f4c9eb324dc32439e5f6dc28ec"
INVENTORY = f"inventory/{SITE}"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Unexpected redirect")


def _plan():
    for role, volume in VOLUMES.items():
        base = f"{SITE}/volumes/{volume}/"
        for level in (*range(8), "root"):
            prefix = base if level == "root" else f"{base}{level}/"
            yield f"sourceaudit/{SITE}-{role}-{level}.json", BASE+prefix+"zarr.json", 4096
            if level in (3, 4, 5):
                query = urlencode({"list-type": "2", "prefix": prefix, "max-keys": 1000})
                yield f"{INVENTORY}/{role}-{level}-0.xml", BASE+"?"+query, 60000


def _read(path, cap):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > cap:
        raise ValueError(f"Missing or oversized local record {path.name}")
    with path.open("rb") as f:
        return f.read(cap+1)


def _records(cache):
    opener = build_opener(ProxyHandler({}), _NoRedirect()) if cache is None else None
    out, remaining = {}, CHARGE
    for name, url, limit in _plan():
        cap = min(limit, remaining)
        if opener is None:
            data = _read(cache/name, cap)
        else:
            request = Request(url, headers={"Accept-Encoding": "identity"})
            with opener.open(request, timeout=45) as response:
                if response.status != 200 or response.geturl() != url:
                    raise ValueError("Unexpected metadata response")
                if int(response.headers.get("Content-Length", "0")) > cap:
                    raise ValueError("Oversized response")
                data = response.read(cap+1)
        if not 0 < len(data) <= cap:
            raise ValueError("Missing or oversized source")
        remaining -= len(data)
        out[name] = data
    # Pin filenames and original bytes before parsing anything, including XML.
    h = sha256()
    for name, data in sorted(out.items()):
        h.update(name.encode()+b"\0"+sha256(data).digest())
    if remaining or h.hexdigest() != SOURCES_SHA256:
        raise ValueError("Source recordings differ from the fixed release")
    return out


def _catalog(records):
    levels = {}
    for role, volume in VOLUMES.items():
        for level in (3, 4, 5):
            prefix = f"{SITE}/volumes/{volume}/{level}/"
            root = ET.fromstring(records[f"{INVENTORY}/{role}-{level}-0.xml"])
            nodes = root.findall("{*}Contents")
            if (root.findtext("{*}Prefix") != prefix or root.findtext("{*}IsTruncated") != "false"
                    or int(root.findtext("{*}KeyCount")) != len(nodes)):
                raise ValueError("Incomplete or wrong listing")
            objects = {}
            for node in nodes:
                full = node.findtext("{*}Key")
                key = full.removeprefix(prefix)
                if (not full.startswith(prefix) or key in objects
                        or not re.fullmatch(r"zarr\.json|c/[0-9]+/[0-9]+/[0-9]+", key)):
                    raise ValueError("Invalid or duplicate object")
                objects[key] = dict(size=int(node.findtext("{*}Size")), etag=node.findtext("{*}ETag"))
            raw = records[f"sourceaudit/{SITE}-{role}-{level}.json"]
            if objects["zarr.json"]["size"] != len(raw):
                raise ValueError("Metadata length mismatch")
            objects["zarr.json"]["metadata"] = raw.decode("utf8")
            levels[BASE+prefix] = dict(complete=True, objects=objects)
    result = dict(site=SITE, charged_bytes=sum(map(len, records.values())), levels=levels)
    data = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    if sha256(data).hexdigest() != CATALOG_SHA256:
        raise ValueError("Catalog digest mismatch")
    return data


def prepare(work, *, from_cache=None, fetch=False):
    """Return the verified catalog path. Existing differing files are never replaced."""
    if fetch and from_cache is not None:
        raise ValueError("Choose one source")
    work = Path(work)
    verify = not fetch and from_cache is None
    records = _records(None if fetch else work if verify else Path(from_cache))
    target = f"{INVENTORY}/catalog.json"
    records[target] = _catalog(records)
    missing = []
    for name, expected in records.items():
        path = work/name
        if path.exists() or path.is_symlink() or verify:
            if _read(path, len(expected)) != expected:
                raise ValueError(f"Existing record differs: {name}")
        else:
            missing.append(name)
    for name in missing:
        path = work/name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(records[name])
    return work/target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--work", type=Path, required=True)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--from-cache", type=Path)
    group.add_argument("--fetch", action="store_true", help="Retrieve exactly 24 pinned public records")
    path = prepare(**vars(cli.parse_args()))
    print(f"Verified {path} ({CATALOG_SHA256}, {CHARGE} source bytes)")
