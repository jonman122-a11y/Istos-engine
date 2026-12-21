"""Istos Direct Vulkan interface. All generation is greedy and independent."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from . import direct, resident

VARIANTS = ("adaptive", "ribbon", "bridge", "round8", "dot8", "dotff", "mma8", "mmaff")


def _options(model, *, binary=None, variant="adaptive", context=512, steps=32,
             reserve_mib=2560, gpu_index=0, profile=False, timeout=120):
    if variant not in VARIANTS or type(profile) is not bool:
        raise ValueError("unsupported variant or profiling value")
    for name, value, lo, hi in (("context", context, 128, 4096), ("steps", steps, 1, 256),
                                 ("reserve_mib", reserve_mib, 0, 1048576), ("gpu_index", gpu_index, 0, 255)):
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"invalid {name}")
    if steps >= context or type(timeout) not in (float, int) or not 0 < timeout <= 3600:
        raise ValueError("invalid generation bounds")
    name = "istos-direct.exe" if os.name == "nt" else "istos-direct"
    exe = Path(sys.executable).parent / name if binary is None else Path(binary)
    if exe.name != name:
        raise ValueError(f"expected a trusted local {name}")
    return SimpleNamespace(model=model, binary=exe, device="direct", direct_variant=variant,
                           context=context, steps=steps, reserve_mib=reserve_mib, gpu_index=gpu_index,
                           profile=profile, timeout=timeout, ids=None, check=False, threads=1,
                           fp32=False, cap_mib=0)


def inspect_model(model, *, binary=None):
    """Read only the header. This cannot establish Vulkan device support or a memory fit."""
    opts = _options(model, binary=binary)
    opts.check = True
    return direct.run(opts)


def generate(model, prompt=None, *, ids=None, **options):
    """Run one raw text prompt or explicit token sequence in a fresh process."""
    if (prompt is None) == (ids is None) or (prompt is not None and not isinstance(prompt, str)):
        raise ValueError("supply either a raw text prompt or token IDs")
    opts = _options(model, **options)
    opts.ids = ids
    return direct.run(opts, prompt)


def session(model, *, monitor=None, **options):
    """Return a context manager yielding send({'prompt': str}) or send({'ids': list[int]})."""
    opts = _options(model, **options)
    return resident.session(opts, monitor=monitor, timeout=opts.timeout)


def run(args):
    """CLI dispatch. Metadata checks never invoke a native process."""
    opts = _options(args.model, binary=args.binary, variant=args.variant, context=args.context,
                    steps=args.steps, reserve_mib=args.reserve_mib, gpu_index=args.gpu_index,
                    profile=args.profile, timeout=args.timeout)
    opts.ids = args.ids
    opts.check = args.check
    if args.resident:
        return resident.serve(opts)
    if opts.check and opts.ids is not None:
        raise ValueError("--check takes no input IDs")
    return direct.run(opts)
