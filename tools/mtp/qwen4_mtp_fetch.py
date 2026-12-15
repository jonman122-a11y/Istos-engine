"""Fetch Qwen4-35B-A3B MTP tensors by byte range from the official BF16 checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/%s/model-%05d-of-00033.safetensors"
REVISION = "e45bb9529f"
SHARDS = (31, 32, 33)
TENSOR_COUNT = 31
MAX_HEADER = 16 << 20
CHUNK_SIZE = 16 << 20
MAX_TENSOR = 1 << 30
MAX_TOTAL = 2 << 30
MAX_SHARD = 16 << 30
MAX_MANIFEST = 64 << 10
NAME = re.compile(r"mtp(?:\.[a-z0-9_]+)+", re.ASCII)
REVISION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", re.ASCII)
SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
CONTENT_RANGE = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", re.ASCII)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def child(root: Path, name: str) -> Path:
    path = root / name
    if path.parent != root or path.is_symlink() or path.resolve() != path:
        raise ValueError(f"unsafe file path {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"expected a regular file at {path}")
    return path


def tensor_size(name: str, dtype: str, shape: list) -> int:
    if len(name) > 160 or not NAME.fullmatch(name):
        raise ValueError(f"invalid MTP tensor name {name!r}")
    if dtype != "BF16" or not isinstance(shape, list) or not 1 <= len(shape) <= 4:
        raise ValueError(f"invalid dtype or shape for {name}")
    if any(type(dim) is not int or not 1 <= dim <= MAX_TENSOR // 2 for dim in shape):
        raise ValueError(f"invalid dimension for {name}")
    size = 2 * math.prod(shape)
    if size > MAX_TENSOR:
        raise ValueError(f"tensor exceeds byte limit for {name}")
    return size


def load_manifest(root: Path) -> dict:
    path = child(root, "manifest.json")
    with path.open("rb") as source:
        raw = source.read(MAX_MANIFEST + 1)
    if len(raw) > MAX_MANIFEST:
        raise ValueError("manifest exceeds byte limit")
    manifest = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(manifest, dict) or len(manifest) > TENSOR_COUNT:
        raise ValueError("invalid MTP manifest")
    total = 0
    for name, entry in manifest.items():
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "shard", "range", "revision", "sha256"}:
            raise ValueError(f"invalid manifest entry for {name!r}")
        size = tensor_size(name, entry["dtype"], entry["shape"])
        total += size
        bounds = entry["range"]
        if (
            type(entry["shard"]) is not int or entry["shard"] not in SHARDS
            or not isinstance(bounds, list) or len(bounds) != 2
            or any(type(offset) is not int for offset in bounds)
            or not 8 <= bounds[0] <= bounds[1] < MAX_SHARD
            or bounds[1] - bounds[0] + 1 != size
            or not isinstance(entry["revision"], str) or not REVISION_NAME.fullmatch(entry["revision"])
            or not isinstance(entry["sha256"], str) or not SHA256.fullmatch(entry["sha256"])
        ):
            raise ValueError(f"invalid manifest metadata for {name}")
    if total > MAX_TOTAL:
        raise ValueError("manifest exceeds total tensor byte limit")
    return manifest


def file_matches(path: Path, entry: dict) -> bool:
    start, end = entry["range"]
    if not path.exists() or path.stat().st_size != end - start + 1:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == entry["sha256"]


def get(url: str, start: int, end: int, retries: int = 4) -> bytes:
    size = end - start + 1
    if not (0 <= start <= end < MAX_SHARD and size <= CHUNK_SIZE and 1 <= retries <= 4):
        raise ValueError("range exceeds request limits")
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{end}",
        "Accept-Encoding": "identity",
        "User-Agent": "istos-mtp-fetch",
    })
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                if response.status != 206 or match is None:
                    raise RuntimeError("server did not return the requested partial content")
                lo, hi, total = map(int, match.groups())
                if (lo, hi) != (start, end) or not end < total <= MAX_SHARD:
                    raise RuntimeError("server returned an invalid byte range")
                data = response.read(size + 1)
            if len(data) != size:
                raise RuntimeError(f"range returned {len(data)} bytes, expected {size}")
            return data
        except (OSError, RuntimeError) as exc:
            if attempt + 1 == retries:
                raise
            print(f"  retry {attempt + 1}: {exc}", file=sys.stderr)
            time.sleep(2 + 3 * attempt)
    raise AssertionError("unreachable after bounded retries")


def header(url: str) -> tuple[dict, int]:
    size = struct.unpack("<Q", get(url, 0, 7))[0]
    if not 2 <= size <= MAX_HEADER:
        raise ValueError("safetensors header exceeds byte limit or is empty")
    data = json.loads(get(url, 8, 7 + size), object_pairs_hook=unique_keys)
    if not isinstance(data, dict):
        raise ValueError("invalid safetensors header")
    return data, 8 + size


def inventory(revision: str) -> dict:
    if not REVISION_NAME.fullmatch(revision):
        raise ValueError("revision must be a commit, branch or tag name without slashes")
    tensors = {}
    total = 0
    for shard in SHARDS:
        entries, base = header(REPO % (revision, shard))
        previous_end = base
        ranges = []
        for name, entry in entries.items():
            if not name.startswith("mtp."):
                continue
            if name in tensors or not isinstance(entry, dict):
                raise ValueError(f"invalid or duplicate tensor {name!r}")
            dtype, shape, offsets = entry.get("dtype"), entry.get("shape"), entry.get("data_offsets")
            size = tensor_size(name, dtype, shape)
            if (
                not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)
                or not 0 <= offsets[0] < offsets[1] <= MAX_SHARD - base
                or offsets[1] - offsets[0] != size
            ):
                raise ValueError(f"invalid tensor byte range for {name}")
            start, end = (base + offset for offset in offsets)
            ranges.append((start, end))
            tensors[name] = dict(dtype=dtype, shape=shape, shard=shard, range=[start, end - 1], revision=revision)
            total += size
        for start, end in sorted(ranges):
            if start < previous_end:
                raise ValueError(f"overlapping MTP tensor ranges in shard {shard}")
            previous_end = end
    if len(tensors) != TENSOR_COUNT or total > MAX_TOTAL:
        raise ValueError(f"expected {TENSOR_COUNT} MTP tensors within the total byte limit")
    return tensors


def atomic_write(path: Path, writer) -> None:
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".mtp-", delete=False) as target:
            temp = Path(target.name)
            writer(target)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def fetch(root: Path, revision: str) -> None:
    tensors = inventory(revision)
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    man_path = child(root, "manifest.json")
    manifest = load_manifest(root) if man_path.exists() else {}
    if manifest.keys() - tensors.keys():
        raise ValueError("manifest contains tensors absent from the selected checkpoint")
    paths = {name: child(root, name + ".bin") for name in tensors}
    for name, entry in sorted(tensors.items()):
        saved = manifest.get(name, {})
        path = paths[name]
        if all(saved.get(key) == value for key, value in entry.items()) and file_matches(path, saved):
            continue
        digest = hashlib.sha256()
        start, end = entry["range"]
        url = REPO % (revision, entry["shard"])

        def write_tensor(target):
            for pos in range(start, end + 1, CHUNK_SIZE):
                data = get(url, pos, min(pos + CHUNK_SIZE - 1, end))
                target.write(data)
                digest.update(data)

        atomic_write(path, write_tensor)
        manifest[name] = dict(entry, sha256=digest.hexdigest())
        raw = (json.dumps(manifest, indent=1) + "\n").encode("utf-8")
        atomic_write(man_path, lambda target: target.write(raw))
        print(f"  {name} {entry['dtype']} {entry['shape']} {(end - start + 1) / 1e6:.1f} MB")
    print(f"{len(manifest)} tensors in {root} (revision {revision})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    try:
        fetch(args.out, args.revision)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
