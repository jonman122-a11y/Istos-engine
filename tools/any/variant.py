"""Compile changed shaders into a folder for istos-any --variants, with the options of the build.

    python tools/any/variant.py DIR FILE [FILE ...] [--source FOLDER] [-D NAME[=VALUE]] [--only NAME,NAME] [--glslc PATH]

FILE: a .comp, or a file that programs include (weights.glsl, grids.h): every program made from it is compiled into DIR as
NAME.spv. --source: where the shaders are read from, src/any if not given; to try a change without touching the checkout, copy
src/any elsewhere, change it there and name that folder. -D adds a macro to all of them. The compiler is the build's own.
"""
import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "any"))
sys.dont_write_bytecode = True
import embed  # noqa: E402


def compiler():
    cache = ROOT / "build-any" / "CMakeCache.txt"
    found = cache.is_file() and re.search(r"^Vulkan_GLSLC_EXECUTABLE:\w+=(.+)$", cache.read_text(errors="replace"), re.M)
    if found:
        return found[1].strip()
    sdk = os.environ.get("VULKAN_SDK")
    if sdk:
        return str(Path(sdk) / "Bin" / "glslc")
    raise SystemExit("no glslc: build the engine once, set VULKAN_SDK, or give --glslc")


def reads(source, name, wanted, seen=()):
    """Is the file `name` one of `wanted`, or does it include one, directly or not?"""
    if name in wanted:
        return True
    path = source / name
    if name in seen or not path.is_file():
        return False
    return any(reads(source, each, wanted, (*seen, name)) for each in re.findall(r'^\s*#include\s+"([^"]+)"', path.read_text(encoding="utf-8"), re.M))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("into", type=Path, metavar="DIR")
    p.add_argument("files", nargs="+", metavar="FILE")
    p.add_argument("--source", type=Path, default=ROOT / "src" / "any")
    p.add_argument("-D", action="append", default=[], dest="macros", metavar="NAME[=VALUE]")
    p.add_argument("--only", help="names of programs, of those the files make")
    p.add_argument("--glslc")
    a = p.parse_args()
    wanted = {Path(f).name for f in a.files}
    for f in wanted:
        if not (a.source / f).is_file():
            raise SystemExit(f"{a.source} has no {f}")
    names = [name for name, (file, _) in embed.PROGRAMS.items() if reads(a.source, file + ".comp", wanted)]
    if a.only:
        only = a.only.split(",")
        if missing := set(only) - set(names):
            raise SystemExit(f"not made from {', '.join(sorted(wanted))}: {', '.join(sorted(missing))}")
        names = only
    if not names:
        raise SystemExit("no program is made from " + ", ".join(sorted(wanted)))
    a.into.mkdir(parents=True, exist_ok=True)
    glslc = a.glslc or compiler()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda name: embed.compile_one(glslc, a.source, name, a.into / (name + ".spv"), a.macros), names))
    print(f"{len(names)} programs in {a.into}")


if __name__ == "__main__":
    main()
