"""The image encoder process (strata-vision.exe, llama.cpp mtmd + mmproj) and the GENI embeddings file.

Encoder line protocol: `READY` once started; `ENC <image> <out>` -> `OK <n_tokens>` or `ERR <msg>` (names relative
to the encoder's working directory, which has no space in its path); `QUIT`. Each output file is one SVE1 record:
int32 magic 0x31455653, n, nx, ny, n_embd, then n * n_embd float32. A request's records are concatenated in prompt
order into one file passed to GENI; the engine maps each run of n <|image_pad|> tokens onto one record.

Pictures are cached by the hash of their normalized bytes (64 files). The encoder starts on the first picture that
is not cached and stops after `elastic_idle_s` without one (or on POST /v1/vision/unload).
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import queue
import subprocess
import tempfile
import threading
import time
import urllib.request
from urllib.request import url2pathname
from pathlib import Path

from . import winjob

IMAGE_URL_MAX = 32 << 20
READY_S = 300.0
ENCODE_S = 300.0
CACHE_FILES = 64


class VisionError(ValueError):
    """A picture that cannot be read (HTTP 400)."""


class VisionDown(RuntimeError):
    """The encoder could not run (HTTP 503)."""


def work_dir() -> Path:
    for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
        try:
            d = Path(tempfile.mkdtemp(prefix="istos-vision-", dir=parent))
        except OSError:
            continue
        if " " not in str(d):
            return d
        try:
            d.rmdir()
        except OSError:
            pass
    return Path(tempfile.mkdtemp(prefix="istos-vision-"))


def read_source(source: str) -> bytes:
    if source.startswith("data:"):
        try:
            return base64.b64decode(source.split(",", 1)[1])
        except (IndexError, ValueError) as e:
            raise VisionError(f"the image's data: URL could not be read ({e})") from None
    if source.startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(urllib.request.Request(source, headers={"User-Agent": "istos"}),
                                        timeout=60) as r:
                data = r.read(IMAGE_URL_MAX + 1)
        except OSError as e:
            raise VisionError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise VisionError(f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB")
        return data
    path = source
    if source.startswith("file://"):
        path = source[7:]
        if path.startswith("/"):   # file:///C:/a%20b.png, the usual form
            try:
                path = url2pathname(path)
            except OSError as e:
                raise VisionError(f"the image's file: URL could not be read ({e})") from None
    if path[:2].replace("\\", "/") == "//" or path.startswith("\\??"):   # Windows takes \\ // \/ and /\ alike
        raise VisionError("an image file must be on this computer (no network paths)")
    if path and os.path.isfile(path):
        try:
            return Path(path).read_bytes()
        except OSError as e:
            raise VisionError(f"the image could not be read ({e})") from None
    raise VisionError("an image must be a data: URL, an http(s) URL or a local file path")


def normalize(data: bytes) -> bytes:
    """JPEG (upright), PNG, BMP and GIF pass; anything else (and a rotated JPEG) becomes an upright RGB PNG."""
    jpeg = data[:3] == b"\xff\xd8\xff"
    passthrough = data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or data[:6] in (b"GIF87a", b"GIF89a")
    if jpeg and not _rotated(data) or passthrough:
        return data
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise VisionError("this image format needs Pillow; JPEG, PNG, BMP and GIF work without it") from None
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        im = ImageOps.exif_transpose(im)
    except Exception as e:  # noqa: BLE001 - any decoder failure is the picture's
        raise VisionError(f"the image could not be read ({e})") from None
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _rotated(data: bytes) -> bool:
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return im.getexif().get(0x0112, 1) not in (None, 0, 1)
    except Exception:  # noqa: BLE001
        return False


def combine(paths: list[Path], into: Path) -> None:
    with open(into, "wb") as out:
        for p in paths:
            with open(p, "rb") as f:
                while True:
                    block = f.read(1 << 20)
                    if not block:
                        break
                    out.write(block)


class VisionEncoder:
    def __init__(self, cfg: dict, cwd: str | None = None, env: dict | None = None, log: str | None = None):
        def absolute(p):
            return p if os.path.isabs(p) else os.path.abspath(os.path.join(cwd or ".", p))
        argv = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        if cfg.get("gpu"):
            argv.append("--gpu")
        if cfg.get("threads"):
            argv += ["--threads", str(cfg["threads"])]
        if cfg.get("max_tokens"):
            argv += ["--max-tokens", str(cfg["max_tokens"])]
        if cfg.get("min_tokens"):
            argv += ["--min-tokens", str(cfg["min_tokens"])]
        self.argv, self.env, self.log_path = argv, env, log
        self.idle_s = float(cfg.get("elastic_idle_s") or 30)
        self.ready_s = float(cfg.get("ready_s") or READY_S)
        self.encode_s = float(cfg.get("encode_s") or ENCODE_S)
        self.dir = work_dir()
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        self.last_used = 0.0
        self._log = None

    # ---------------------------------------------------------------- process
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _readline(self, timeout: float, what: str) -> str:
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            # the caller stops the encoder through stop(kill=True), the one checked shutdown path
            raise VisionDown(f"{what}: it said nothing for {timeout:.0f} s") from None

    def start(self) -> None:
        if self.alive():
            return
        self.stop()
        self._log = open(self.log_path, "a", encoding="utf-8") if self.log_path else None
        try:
            self.proc = subprocess.Popen(self.argv, cwd=str(self.dir), env=self.env, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=self._log or subprocess.DEVNULL, text=True,
                                         encoding="utf-8", errors="replace", bufsize=1)
        except OSError as e:
            self.proc = None
            raise VisionDown(f"the image encoder could not be started: {e}") from None
        winjob.contain(self.proc)
        try:
            line = self._readline(self.ready_s, "the image encoder did not start")
        except VisionDown:
            self.stop(kill=True)   # keeps the handle when the process outlives the kill, so it is not lost
            raise
        if not line.startswith("READY"):
            self.stop(kill=True)
            raise VisionDown("the image encoder did not start" + (f": {line[4:].strip()}" if line.startswith("ERR")
                                                                   else ""))

    def stop(self, kill: bool = False) -> bool:
        """Stop the encoder; True when no encoder process remains. The one checked shutdown path, for unloads and
        timeouts alike: a process that outlives QUIT and kill keeps its handle and its pipes (a reader thread may
        still be blocked on stdout), so alive() stays true, a later stop can try again, and the caller reports that
        the exit could not be confirmed instead of "already stopped"."""
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                if kill:
                    raise OSError
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if proc.poll() is None:
                self.proc = proc
                return False
            for pipe in (proc.stdin, proc.stdout):   # the process is gone: its pipes give EOF, so this cannot block
                try:
                    pipe.close()
                except (OSError, ValueError, AttributeError):
                    pass
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None
        return True

    def shutdown(self) -> None:
        self.stop()
        for p in self.dir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            self.dir.rmdir()
        except OSError:
            pass

    # ---------------------------------------------------------------- pictures
    def key_of(self, source: str) -> tuple[str, bytes]:
        data = normalize(read_source(source))
        return hashlib.sha256(data).hexdigest()[:32], data

    def encode(self, source: str, keep=()) -> tuple[Path, int]:
        key, data = self.key_of(source)
        with self.lock:
            self.last_used = time.time()
            hit = self.cache.pop(key, None)
            if hit is not None and hit[0].exists():
                self.cache[key] = hit
                return hit
            self.start()
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            try:
                try:
                    self.proc.stdin.write(f"ENC {img.name} {out.name}\n")
                    self.proc.stdin.flush()
                except (OSError, AttributeError, ValueError) as e:
                    self.stop(kill=True)
                    raise VisionDown(f"the image encoder is not running ({type(e).__name__})") from None
                try:
                    line = self._readline(self.encode_s, "the image could not be read").strip()
                except VisionDown as e:
                    self.stop(kill=True)   # as at start: a process that outlives the kill stays visible
                    raise VisionError(str(e)) from None
            finally:
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise VisionError("the image could not be read: " + (line[4:] if line.startswith("ERR")
                                                                     else "the vision encoder stopped"))
            try:
                n = int(line.split()[1])
            except (IndexError, ValueError):
                raise VisionError("the image encoder gave no token count") from None
            self.cache[key] = (out, n)
            held = {str(p) for p in keep} | {str(out)}
            for old in list(self.cache):
                if len(self.cache) <= CACHE_FILES:
                    break
                if str(self.cache[old][0]) not in held:
                    self.cache.pop(old)[0].unlink(missing_ok=True)
            self.last_used = time.time()
            return self.cache[key]

    def encode_all(self, sources: list[str], cancel=None) -> list[tuple[Path, int]]:
        out = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ConnectionAbortedError("client gone")
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def idle_down(self, force: bool = False) -> str:
        """"down" (stopped), "nothing" (not running) or "busy" (a picture came within the idle time)."""
        if not self.alive():
            return "nothing"
        if not force and time.time() - self.last_used < self.idle_s:
            return "busy"
        with self.lock:   # after waiting for a picture that was being read, the idle time starts again
            if not force and time.time() - self.last_used < self.idle_s:
                return "busy"
            if not self.stop():
                raise VisionDown("the image encoder did not exit")
            return "down"

