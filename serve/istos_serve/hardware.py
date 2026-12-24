"""Hardware readings for GET /metrics: CPU busy %, RAM used/total (bytes), GPU utilisation % and memory (bytes).

Read on request through Windows APIs (kernel32 GetSystemTimes / GlobalMemoryStatusEx, NVML from the driver's
nvml.dll), at most once a second; nothing runs in the background. Anything that cannot be read is left out, and on
other systems the snapshot is empty. The field names are the ones a slow-request monitor reads.
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from ctypes import wintypes


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _NvmlUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


NVML_PATHS = (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll"),
              os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI",
                           "nvml.dll"))


def _ft(ft: wintypes.FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


class Hardware:
    def __init__(self, gpu_index: int = 0, min_interval_s: float = 1.0, clock=time.monotonic):
        self.gpu_index, self.min_interval_s, self.clock = gpu_index, min_interval_s, clock
        self._lock = threading.Lock()
        self._last: dict | None = None
        self._at = 0.0
        self._cpu_prev: tuple[int, int] | None = None
        self._nvml = None
        self._dev = None
        self._nvml_tried = False
        self._win = os.name == "nt"

    def snapshot(self) -> dict:
        with self._lock:
            now = self.clock()
            if self._last is not None and now - self._at < self.min_interval_s:
                return dict(self._last)
            out: dict = {}
            if self._win:
                for part in (self._ram, self._cpu, self._gpu):
                    try:
                        out.update(part())
                    except Exception:   # noqa: BLE001 - a reading that fails is left out
                        pass
            self._last, self._at = out, now
            return dict(out)

    def _ram(self) -> dict:
        m = _MemStatus()
        m.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return {}
        return {"ram_total": int(m.ullTotalPhys), "ram_used": int(m.ullTotalPhys - m.ullAvailPhys)}

    def _cpu(self) -> dict:
        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return {}
        busy_total = (_ft(kernel) + _ft(user), _ft(idle))     # kernel time includes idle time
        prev, self._cpu_prev = self._cpu_prev, busy_total
        if prev is None:
            return {}
        total = busy_total[0] - prev[0]
        if total <= 0:
            return {}
        return {"cpu": round(100.0 * (total - (busy_total[1] - prev[1])) / total, 1)}

    def _gpu(self) -> dict:
        if not self._nvml_tried:
            self._nvml_tried = True
            for path in NVML_PATHS:
                if os.path.exists(path):
                    lib = ctypes.CDLL(path)
                    dev = ctypes.c_void_p()
                    if lib.nvmlInit_v2() == 0 and lib.nvmlDeviceGetHandleByIndex_v2(self.gpu_index,
                                                                                  ctypes.byref(dev)) == 0:
                        self._nvml, self._dev = lib, dev
                    break
        if self._nvml is None:
            return {}
        out = {}
        u, m = _NvmlUtil(), _NvmlMem()
        if self._nvml.nvmlDeviceGetUtilizationRates(self._dev, ctypes.byref(u)) == 0:
            out["gpu_util"] = int(u.gpu)
        if self._nvml.nvmlDeviceGetMemoryInfo(self._dev, ctypes.byref(m)) == 0:
            out.update(gpu_mem_used=int(m.used), gpu_mem_total=int(m.total))
        return out
