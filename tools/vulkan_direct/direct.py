"""Opt-in direct Vulkan execution. No llama.cpp reader, tokenizer or runtime."""

import json
import math
import re
import subprocess
from pathlib import Path
from time import perf_counter

from . import direct_model, portable

_VARIANTS = (
    "plain",
    "tiled",
    "fast",
    "wide",
    "matrix",
    "vector",
    "panel",
    "adaptive",
    "compact",
    "planes",
    "pair",
    "combined",
    "reuse",
    "submit",
    "stream",
    "twins",
    "slab",
    "warps",
    "pipeline",
    "fused",
    "joined",
    "winner",
    "deep",
    "shallow",
    "overlap",
    "spread",
    "shuffle",
    "channels",
    "reuse96",
    "halfslab",
    "packed",
    "layered",
    "together",
    "fixed",
    "hybrid",
    "rowrms",
    "short",
    "quickstep",
    "panelpair",
    "lookahead",
    "rapid",
    "eager",
    "sprint",
    "ladder",
    "record",
    "replay",
    "ahead",
    "fly",
    "local",
    "relay",
    "roof",
    "cascade",
    "duo",
    "stripes",
    "weave",
    "ribbon",
    "roll",
    "broad", "halfinput", "broadhalf", "gateduo", "gate64", "down64",
    "narrowpair", "duodown", "broadduo", "halfduo", "bothduo",
    "nearby", "band8", "digits", "pairbits", "pitch80", "neardigits", "nearpair",
    "panelall", "gateprompt", "allgate", "key8", "prefix8", "qbits",
    "headbits", "jointqk", "mixkey", "mixprefix", "mixbits", "bridge", "bridgeplain",
    "dot8", "dotff", "mma8", "mmaff", "round8",
)
_DYNAMIC_STEPS = frozenset((
    "record", "replay", "fly", "relay", "roof", "cascade",
    "duo", "stripes", "weave", "ribbon", "roll",
    "broad", "halfinput", "broadhalf", "gateduo", "gate64", "down64",
    "narrowpair", "duodown", "broadduo", "halfduo", "bothduo",
    "nearby", "band8", "digits", "pairbits", "pitch80", "neardigits", "nearpair",
    "panelall", "gateprompt", "allgate", "key8", "prefix8", "qbits",
    "headbits", "jointqk", "mixkey", "mixprefix", "mixbits", "bridge", "bridgeplain",
    "dot8", "dotff", "mma8", "mmaff", "round8",
))
_FIELDS = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "attn_q_norm",
    "attn_k_norm",
    "attn_norm",
    "ffn_norm",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)


def _request(model, tokens, variants, *, index, reserve, ctx, steps, bench, profile):
    names = ["token_embd.weight", "output.weight", "output_norm.weight"]
    names.extend(f"blk.{i}.{field}.weight" for i in range(36) for field in _FIELDS)
    if set(names) != set(model.tensors) or len(names) != 399:
        raise ValueError("wrong tensor set")
    ids = model.validate_ids(tokens)
    prompt_count = len(ids) - (steps if bench else 0)
    path = str(model.path)
    if (
        any(c in path for c in "\r\n\0")
        or not 1 <= len(variants) <= 12
        or len(set(variants)) != len(variants)
        or (not bench and len(variants) != 1)
        or not 0 <= index <= 255
        or not 0 <= reserve <= 1048576
        or not 128 <= ctx <= 4096
        or not 1 <= steps <= 256
        or not 1 <= prompt_count <= ctx - steps
        or (bench and (prompt_count != 192 or steps != 64))
        or (bench and ctx < 258 and any(
            name in _DYNAMIC_STEPS
            for name in variants
        ))
    ):
        raise ValueError("unsupported direct Vulkan request")
    values = [
        index,
        reserve,
        ctx,
        prompt_count,
        steps,
        int(bench),
        int(profile),
        len(variants),
    ]
    values.extend(_VARIANTS.index(v) for v in variants)
    values.extend(ids)
    values.extend([len(model.eog), *sorted(model.eog)])
    values.extend(model.tensors[name][0] for name in names)
    return ("FVD1\n" + path + "\n" + " ".join(map(str, values)) + "\n").encode("utf8")


def _invoke(exe, packet, *, runner=subprocess.run, env=None, timeout=1200):
    exe = portable.local_path(exe)
    proc = runner(
        [str(exe)],
        input=packet,
        capture_output=True,
        cwd=exe.parent,
        env=env,
        timeout=timeout,
    )
    try:
        data = json.loads(proc.stdout) if len(proc.stdout) <= 2**20 else None
    except (ValueError, UnicodeError):
        data = None
    if not isinstance(data, dict):
        raise RuntimeError("direct_worker_failed")  # noqa: TRY004 - subprocess failure
    if proc.returncode or "error" in data:
        code = data.get("error")
        raise RuntimeError(
            code
            if isinstance(code, str) and re.fullmatch("[a-z_]{1,64}", code)
            else "direct_worker_failed"
        )
    if data.get("api") != "direct" or not data.get("device"):
        raise ValueError("wrong_worker")
    if hasattr(proc, "trim_stats"):
        data["ram_trim"] = proc.trim_stats
    return data


def benchmark(exe, model_path, fixed_ids, variants, *, runner, env, timeout):
    model = direct_model.load(portable.local_path(model_path))
    request = _request(
        model,
        fixed_ids,
        variants,
        index=0,
        reserve=2560,
        ctx=512,
        steps=64,
        bench=True,
        profile=True,
    )
    return _invoke(exe, request, runner=runner, env=env, timeout=timeout)


def _prepare(args):
    if args.cap_mib or args.fp32 or args.threads != 1:
        raise ValueError("direct uses GPU-only Q6_K and a single host thread")
    exe = args.binary
    model = direct_model.load(portable.local_path(args.model))
    meta = {
        "backend": "direct",
        "requested_device": "direct",
        "device": None,
        "format": "gguf",
        "model_type": "qwen3",
        "quant": "Q6_K",
        "verified_inference": False,
        "tensor_count": len(model.tensors),
        "missing_for_gpu": [] if exe.is_file() else ["istos-direct"],
        "text_tokenizer": model._tokenizer is not None,
    }
    if not args.check and not exe.is_file():
        raise ValueError("build istos-direct and pass its path with --binary")
    return model, meta, exe


def _inputs(model, args, prompt):
    if args.ids is not None:
        if prompt is not None:
            raise ValueError("use raw ids or a prompt")
        return model.validate_ids(args.ids)
    prompt = portable._text() if prompt is None else prompt
    if not prompt.strip() or len(prompt.encode("utf8")) > 16384 or chr(0) in prompt:
        raise ValueError("expected a nonempty prompt up to 16384 UTF-8 bytes")
    return model.encode(prompt)


def run(args, prompt=None):
    start = perf_counter()
    model, meta, exe = _prepare(args)
    if args.check:
        return meta
    inputs = _inputs(model, args, prompt)
    variant = getattr(args, "direct_variant", None) or "adaptive"
    packet = _request(
        model,
        inputs,
        [variant],
        index=args.gpu_index,
        reserve=args.reserve_mib,
        ctx=args.context,
        steps=args.steps,
        bench=False,
        profile=args.profile,
    )
    data = _invoke(exe, packet, timeout=args.timeout)
    return _response(model, meta, args, inputs, variant, data, start)


def _response(model, meta, args, inputs, variant, data, start):
    arm = data["variants"][variant]
    sample = arm["greedy"]
    ids = model.validate_ids(sample["predictions"])
    if (
        not 1 <= len(ids) <= args.steps
        or any(i in model.eog for i in ids[:-1])
        or sample["finish"] != ("eog" if ids[-1] in model.eog else "length")
        or (ids[-1] not in model.eog and len(ids) < args.steps)
        or not 0 < sample["prefill_ms"] < math.inf
        or not 0 <= sample["decode_ms"] < math.inf
        or (len(ids) > 1 and sample["decode_ms"] == 0)
        or not 0
        < data["allocated_bytes"]
        <= data["free_before"] - (args.reserve_mib << 20)
    ):
        raise ValueError("inconsistent direct Vulkan generation")
    text = (
        None
        if args.ids is not None
        else model.decode(ids[:-1] if ids[-1] in model.eog else ids)
    )
    return {
        **meta,
        "device": data["device"],
        "variant": variant,
        "matrix_width": data.get("matrix_width", 0),
        "int_matrix_width": data.get("int_matrix_width"),
        "int_matrix_k": data.get("int_matrix_k"),
        "int_matrix_saturating": data.get("int_matrix_saturating"),
        "packed_dot_accelerated": data.get("packed_dot_accelerated"),
        # Older binaries only attest placement. Missing evidence is unknown.
        "kernel_dispatches": sample.get("kernel_dispatches"),
        "greedy_selection": ("gpu" if _VARIANTS.index(variant) >= 21 else "cpu")
        if "kernel_dispatches" in sample else None,
        "verified_inference": True,
        "placement": "gpu",
        "allocated_bytes": data["allocated_bytes"],
        "text": text,
        "ids": ids,
        "input_tokens": len(inputs),
        "tokens": len(ids),
        "finish": sample["finish"],
        "prefill_ms": sample["prefill_ms"],
        "decode_ms": sample["decode_ms"],
        "load_ms": data["load_ms"],
        "layout_ms": arm.get("layout_ms", 0),
        "decode_tokens_per_second": (
            1000 * (len(ids) - 1) / sample["decode_ms"] if len(ids) > 1 else None
        ),
        "seconds_with_load": perf_counter() - start,
        "profile_ms": arm["profile_ms"],
        "timestamps": data["timestamps"],
    }
