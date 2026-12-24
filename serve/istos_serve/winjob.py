"""Windows: tie child processes to this server's lifetime with a kill-on-close job object.

The job's only handle is held by this process, so however the server ends (taskkill /T, a crash, the console
closing) Windows closes the handle and kills every process in the job: the engine and the vision encoder never
outlive the server. The server itself stays outside the job. Elsewhere this is a no-op.
"""
from __future__ import annotations

import os
import threading

_lock = threading.Lock()
_job_handle = None

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [("ReadOperationCount", ctypes.c_ulonglong), ("WriteOperationCount", ctypes.c_ulonglong),
                    ("OtherOperationCount", ctypes.c_ulonglong), ("ReadTransferCount", ctypes.c_ulonglong),
                    ("WriteTransferCount", ctypes.c_ulonglong), ("OtherTransferCount", ctypes.c_ulonglong)]

    class _BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BASIC_LIMIT), ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    _KILL_ON_JOB_CLOSE = 0x2000
    _EXTENDED_LIMIT_CLASS = 9

    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)

    def _create_job():
        handle = _kernel32.CreateJobObjectW(None, None)
        if not handle:
            return None
        limits = _EXTENDED_LIMIT()
        limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
        ok = _kernel32.SetInformationJobObject(handle, _EXTENDED_LIMIT_CLASS, ctypes.byref(limits),
                                               ctypes.sizeof(limits))
        if not ok:
            _kernel32.CloseHandle(handle)
            return None
        return handle

    # Process activity for the frozen-engine check (CPU time and I/O bytes) without psutil.
    class _FILETIME(ctypes.Structure):
        _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]

    _kernel32.GetProcessTimes.restype = wintypes.BOOL
    _kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE, ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME),
                                          ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME))
    _kernel32.GetProcessIoCounters.restype = wintypes.BOOL
    _kernel32.GetProcessIoCounters.argtypes = (wintypes.HANDLE, ctypes.POINTER(_IO_COUNTERS))

    def activity(proc) -> tuple[float, int] | None:
        """(CPU seconds, I/O bytes) used so far by a subprocess.Popen, or None."""
        try:
            h = wintypes.HANDLE(int(proc._handle))
            c, e, k, u = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
            if not _kernel32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
                return None
            io = _IO_COUNTERS()
            if not _kernel32.GetProcessIoCounters(h, ctypes.byref(io)):
                return None
            cpu = ((k.hi << 32 | k.lo) + (u.hi << 32 | u.lo)) / 1e7
            return cpu, int(io.ReadTransferCount + io.WriteTransferCount)
        except (AttributeError, OSError, ValueError, TypeError):
            return None
else:
    def activity(proc) -> tuple[float, int] | None:
        try:
            with open(f"/proc/{proc.pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
            io = 0
            try:
                with open(f"/proc/{proc.pid}/io") as f:
                    for line in f:
                        if line.startswith(("read_bytes", "write_bytes")):
                            io += int(line.split()[1])
            except OSError:
                pass
            return cpu, io
        except (OSError, ValueError, IndexError):
            return None


def contain(proc) -> bool:
    """Put a started subprocess.Popen into the kill-on-close job. False (harmless) when that is not possible."""
    global _job_handle
    if os.name != "nt" or proc is None:
        return False
    with _lock:
        if _job_handle is None:
            _job_handle = _create_job() or 0
        if not _job_handle:
            return False
    try:
        return bool(_kernel32.AssignProcessToJobObject(_job_handle, int(proc._handle)))
    except (AttributeError, OSError, ValueError):
        return False
