"""Offline contract and Windows import checks. Never pass a model to this test."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check(ok, where):
    if not ok:
        raise RuntimeError(where)


def test(exe, dumpbin):
    dep = subprocess.check_output([dumpbin, "/dependents", exe], text=True)
    imports = {x.lower() for x in re.findall(r"(?im)^\s*([\w.-]+\.dll)\s*$", dep)}
    windows = {"kernel32.dll", "advapi32.dll", "psapi.dll"}
    check("kernel32.dll" in imports and imports <= windows, "unexpected runtime dependencies")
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
        (["--serve", "--offload", "split"], 2, "unsupported"),
        (["--chat", "--threads", "0"], 2, "threads"),
        (["--smoke", "--threads", "5"], 2, "threads"),
        (["--serve", "--threads", "4", "--threads", "3"], 2, "repeated"),
        (["--smoke", "--native-gguf", "one"], 2, "both"),
        (["--chat", "--ple-gguf", "one"], 2, "both"),
        (["--smoke", "--threads", "1"], 1, "GGUF size"),
        (["--serve", "--native-gguf", "a", "--ple-gguf", "b"], 1, "GGUF size"),
        (["--chat"], 1, "GGUF size"),
    ]
    with tempfile.TemporaryDirectory() as td:
        for name in ("a", "b"):
            (Path(td) / name).write_bytes(b"GGUF")
        for args, code, marker in cases:
            r = subprocess.run([exe, *args], cwd=td, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=10)
            check(r.returncode == code and marker in r.stderr + r.stdout and "READY" not in r.stdout
                  and "PHASE " not in r.stderr,
                  f"bad result for {args} rc {r.returncode}")
    print("PASS", len(cases), "offline checks, imports", sorted(imports))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_cpu.py <istos-cpu.exe> <dumpbin.exe>")
    test(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
