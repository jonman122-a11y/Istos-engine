"""Local files and bounded input for the standalone Istos worker."""
import os
import sys
from pathlib import Path


def local_path(value):
    raw = os.fspath(value)
    if not raw or raw.startswith(("//", chr(92) * 2)) or "://" in raw or ".." in Path(raw).parts:
        raise ValueError("expected a direct local path")
    path = Path(os.path.abspath(raw))
    if path.anchor.startswith((chr(92) * 2, "//")) or path.resolve(strict=True) != path or path.is_symlink():
        raise ValueError("use an unredirected local file")
    if not path.is_file():
        raise ValueError("expected a regular file")
    return path


def _text():
    return sys.stdin.buffer.read(16385).decode("utf-8")
