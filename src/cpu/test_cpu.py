"""Offline contract and Windows import checks. Never pass a model to this test."""
from pathlib import Path
import mmap
import secrets
import os
import re
import subprocess
import sys
import tempfile


def check(ok, where):
    if not ok:
        raise RuntimeError(where)


def test(exe, dumpbin, vulkan=False):
    dep = subprocess.check_output([dumpbin, "/dependents", exe], text=True)
    imports = {x.lower() for x in re.findall(r"(?im)^\s*([\w.-]+\.dll)\s*$", dep)}
    windows = {"kernel32.dll", "advapi32.dll", "psapi.dll"}
    optional = {"vulkan-1.dll"} if vulkan else set()
    check("kernel32.dll" in imports and optional <= imports <= (windows | optional),
          "unexpected runtime dependencies")
    cases = [
        ([], 2, "choose"),
        (["--self-test"], 0, "PASS"),
        (["--phase-check"], 0, "PASS"),
        (["--phase-check", "--threads", "4"], 2, "unrecognized"),
        (["--serve", "--batch", "0"], 2, "batch"),
        (["--serve", "--batch", "17"], 2, "batch"),
        (["--serve", "--batch", "34x"], 2, "batch"),
        (["--serve", "--batch", "32", "--batch", "16"], 2, "repeated"),
        (["--serve", "--profile", "on"], 2, "profile"),
        (["--serve", "--profile", "phases", "--profile", "phases"], 2, "repeated"),
        (["--serve", "--profile"], 2, "missing"),
        (["--serve", "--prefix-cache"], 2, "missing"),
        (["--chat", "--prefix-cache", "aligned"], 2, "prefix cache"),
        (["--chat", "--prefix-cache", "aligned-branch"], 2, "prefix cache"),
        (["--serve", "--prefix-cache", "arbitrary"], 2, "prefix cache"),
        (["--serve", "--batch", "16", "--threads", "4"], 1, "GGUF size"),
        (["--serve", "--batch", "32"], 1, "GGUF size"),
        (["--serve", "--batch", "34", "--profile", "phases"], 1, "GGUF size"),
        (["--serve", "--ctx", "256"], 1, "GGUF size"),
        (["--serve", "--ctx", "512"], 1, "GGUF size"),
        (["--serve", "--ctx", "1024"], 1, "GGUF size"),
        (["--serve", "--ctx", "2048"], 1, "GGUF size"),
        (["--serve", "--ctx", "0"], 2, "context"),
        (["--serve", "--ctx", "768"], 2, "context"),
        (["--serve", "--ctx", "4096"], 2, "context"),
        (["--serve", "--ctx", "512x"], 2, "context"),
        (["--serve", "--ctx"], 2, "missing"),
        (["--serve", "--ctx", "256", "--ctx", "512"], 2, "repeated"),
        (["--memory-check", "bad"], 2, "unrecognized"),
        (["--memory-check", "--threads", "1"], 2, "unrecognized"),
        (["--self-test", "bad"], 2, "unrecognized"),
        (["--serve", "--spec", "3"], 2, "unsupported"),
        (["--chat", "--threads", "0"], 2, "threads"),
        (["--smoke", "--threads", "5"], 2, "threads"),
        (["--serve", "--threads", "4", "--threads", "3"], 2, "repeated"),
        (["--smoke", "--native-gguf", "one"], 2, "both"),
        (["--chat", "--ple-gguf", "one"], 2, "both"),
        (["--smoke", "--threads", "1"], 1, "GGUF size"),
        (["--serve", "--native-gguf", "a", "--ple-gguf", "b"], 1, "GGUF size"),
        (["--chat"], 1, "GGUF size"),
    ]
    if vulkan:
        # Use only syntactically invalid inputs and the model-free self-test.
        # Never give this executable valid probe or model arguments here.
        cases = [
            ([], 2, "choose"),
            (["--self-test"], 0, "PASS"),
            (["--vulkan-probe", "--threads", "4"], 2, "unrecognized"),
            (["--serve", "--prefix-cache", "aligned"], 2, "ordinary CPU build"),
            (["--serve", "--ctx", "768"], 2, "context"),
            (["--serve", "--native-gguf", "one"], 2, "both"),
            (["--serve", "--spec", "3"], 2, "unsupported"),
        ]
    else:
        cases.extend([
            (["--serve", "--prefix-cache", "aligned"], 1, "GGUF size"),
            (["--serve", "--prefix-cache", "off"], 1, "GGUF size"),
            (["--serve", "--prefix-cache", "aligned-branch"], 1, "GGUF size"),
            (["--serve", "--prefix-cache", "aligned", "--prefix-cache", "aligned"], 2, "repeated"),
        ])
    with tempfile.TemporaryDirectory() as td:
        if not vulkan:
            name = "Local\\Istos.Resource." + secrets.token_hex(16)
            with mmap.mmap(-1, 16, tagname=name) as memory:
                env = {**os.environ, "ISTOS_DESKTOP_RESOURCE": name, "ISTOS_CPU_PREFIX": "aligned",
                       "ISTOS_CPU_GREEDY": "avx2", "CUDA_VISIBLE_DEVICES": "-1"}
                trial = subprocess.run([exe, "--self-test"], cwd=td, env=env, stdin=subprocess.DEVNULL,
                                       capture_output=True, timeout=10)
                check(trial.returncode == 0 and int.from_bytes(memory[8:12], "little") == 1,
                      "new worker did not acknowledge the Desktop channel")
        for name in ("a", "b"):
            (Path(td) / name).write_bytes(b"GGUF")
        for args, code, marker in cases:
            r = subprocess.run([exe, *args], cwd=td, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
            check(r.returncode == code and marker in r.stderr + r.stdout and "READY" not in r.stdout
                  and "PHASE " not in r.stderr,
                  f"bad result for {args} rc {r.returncode}")
    print("PASS", len(cases) + (0 if vulkan else 1), "offline checks, imports", sorted(imports))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[3:] not in ([], ["--vulkan"]):
        raise SystemExit("expected engine, dumpbin and optional --vulkan")
    test(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:3]),
         vulkan=sys.argv[3:] == ["--vulkan"])
