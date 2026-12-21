"""Run or inspect a trusted local Qwen3-8B Q6_K model with Istos Direct Vulkan."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from . import VARIANTS, run


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("model", type=Path)
    cli.add_argument("--binary", type=Path, help="Absolute path to a trusted istos-direct worker")
    cli.add_argument("--variant", choices=VARIANTS, default="adaptive")
    cli.add_argument("--context", type=int, default=512)
    cli.add_argument("--steps", type=int, default=32)
    cli.add_argument("--reserve-mib", type=int, default=2560)
    cli.add_argument("--gpu-index", type=int, default=0)
    cli.add_argument("--profile", action="store_true")
    cli.add_argument("--timeout", type=float, default=120)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate metadata without opening a GPU")
    mode.add_argument("--ids", type=int, nargs="+")
    mode.add_argument("--resident", action="store_true", help="Read one JSON request per line")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        reply = run(args)
        if reply is not None:
            print(json.dumps(reply, allow_nan=False), flush=True)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        # Do not echo a failed request, path or native stderr.
        code = str(exc) if isinstance(exc, RuntimeError) and re.fullmatch("[a-z_]{1,64}", str(exc)) else None
        print(json.dumps({"error": code or type(exc).__name__}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
