"""Offline Windows integration checks for Istos's managed native DeepSeek worker."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

istos, fixture = map(Path, sys.argv[1:])
model_args = ["-m", "weights \u03a9\\test fixture.gguf",
              "--engram", 'a path with "quotes" and a trailing slash\\']
env = {**os.environ, "DS41_ARENA_GIB": "140"}
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
kernel.OpenProcess.restype = ctypes.c_void_p
kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
kernel.CloseHandle.argtypes = [ctypes.c_void_p]
kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]


def read(proc):
    value = proc.stdout.readline()
    if not value:
        raise AssertionError(f"worker closed stdout (exit {proc.poll()})")
    return value.rstrip("\r\n")


def send(proc, command):
    proc.stdin.write(command + "\n")
    proc.stdin.flush()


with tempfile.TemporaryDirectory(prefix="istos worker \u03a9 ") as temp:
    worker = Path(temp) / "fake ds41.exe"
    shutil.copyfile(fixture, worker)
    args = ["deepseek", "--worker", str(worker), "--", *model_args]
    for prefix, extra, arena in [(["--serve"], ["--arena-gib", "28"], 28),
                                 ([], ["--serve"], 28), ([], ["--arena-gib", "12"], 12)]:
        proc = subprocess.Popen([istos, *prefix, *args, *extra], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        try:
            assert read(proc) == "READY 4096 stop"
            send(proc, "INFO")
            _, budget = read(proc).split()
            assert int(budget) == arena
            send(proc, "GEN 4 1,2")
            assert read(proc) == "T 7"  # visible while generation is still running
            send(proc, "STOP")
            assert read(proc).split()[5] == "cancel"
            send(proc, "GEN 1 1,2")
            assert read(proc) == "T 7"
            assert read(proc).split()[5] == "length"
            send(proc, "QUIT")
            assert proc.wait(timeout=10) == 23
        finally:
            proc.kill()
            proc.communicate(timeout=10)

    for extra in (["--arena-gib", "29"], ["--arena-gib", "28", "--arena-gib", "28"],
                  ["--arena-gib=29"], ["--arena-gib"], ["--arena-gib", "auto"], ["--vision"]):
        result = subprocess.run([istos, *args, *extra], capture_output=True, timeout=10)
        assert result.returncode == 2 and not result.stdout, (extra, result)

    for path, code in [("fake.exe", 2), (str(Path(temp) / "missing.exe"), 1)]:
        result = subprocess.run([istos, "deepseek", "--worker", path, "--", *model_args],
                                capture_output=True, timeout=10)
        assert result.returncode == code and not result.stdout, result

    proc = subprocess.Popen([istos, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    handle = None
    try:
        assert read(proc) == "READY 4096 stop"
        send(proc, "INFO")
        pid, _ = read(proc).split()
        handle = kernel.OpenProcess(0x100001, False, int(pid))  # SYNCHRONIZE | PROCESS_TERMINATE
        assert handle, ctypes.get_last_error()
        proc.kill()
        proc.wait(timeout=10)
        assert kernel.WaitForSingleObject(handle, 5000) == 0, "worker outlived terminated Istos parent"
    finally:
        if handle:
            if kernel.WaitForSingleObject(handle, 0) != 0:
                kernel.TerminateProcess(handle, 99)
            kernel.CloseHandle(handle)
        proc.kill()
        proc.communicate(timeout=10)
