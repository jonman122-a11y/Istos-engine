"""HTTP surface (standard library ThreadingHTTPServer, HTTP/1.0 so every response ends with the connection).

GET  /health                 {"status", "service": "istos", "model", "loaded", "max_context", "images"}
GET  /v1/status, /metrics    a small JSON view of the service (no prompts or answers)
POST /v1/chat/completions    OpenAI chat completions, streaming (SSE) and not
POST /v1/load, /v1/unload    start / stop the engine (409 while a request runs or waits)
POST /v1/vision/unload       stop the image encoder: {"status": "down" | "nothing", "encoder_loaded": false}
"""
from __future__ import annotations

import json
import logging
import re
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .hardware import Hardware
from .engine import EngineDied, EngineNonFinite, EngineStarting, EngineStuck
from .service import ClientGone, ModelBusy, Service, collect, validated_chunks
from .structured import StructuredOutputFailed
from .vision import VisionDown

LOG = logging.getLogger("istos_serve.http")
BODY_MAX = 256 << 20
STREAM_WRITE_TIMEOUT_S = 60.0


# A client that cuts a text in the middle of an emoji sends half a letter, which no tokenizer takes. One in the history
# would refuse every later message of that chat, so it is read as an unknown letter.
_HALF, _HALF_BYTES = re.compile("[\ud800-\udfff]"), re.compile(rb"\\u[dD][89a-fA-F]|\xed[\xa0-\xbf]")


def _whole_letters(value):
    if isinstance(value, str):
        return _HALF.sub("\ufffd", value)
    if isinstance(value, dict):
        return {_whole_letters(k): _whole_letters(v) for k, v in value.items()}
    return [_whole_letters(v) for v in value] if isinstance(value, list) else value


def _bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8", "replace")


def make_handler(svc: Service):
    hardware = Hardware()

    class Handler(BaseHTTPRequestHandler):
        server_version = f"istos-serve/{__version__}"
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):          # metadata only: method, path, status
            LOG.debug("%s %s", self.address_string(), fmt % args)

        # ------------------------------------------------------------ plumbing
        def _json(self, code: int, body: dict, headers: dict | None = None):
            data = _bytes(body)
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, str(v))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass

        def _error(self, code: int, kind: str, message: str):
            self._json(code, {"error": {"type": kind, "message": message}})

        def _body(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise ValueError("invalid Content-Length") from None
            if length < 0 or length > BODY_MAX:
                raise ValueError("request body too large")
            raw = self.rfile.read(length) if length else b""
            if not raw.strip():
                return {}
            try:
                body = json.loads(raw)
            except ValueError:
                raise ValueError("the body is not JSON") from None
            if not isinstance(body, dict):
                raise ValueError("send a JSON object")
            return _whole_letters(body) if _HALF_BYTES.search(raw) else body

        def _watch(self, cancel: threading.Event) -> threading.Event:
            """Set `cancel` when the client hangs up (the socket reads EOF)."""
            done = threading.Event()
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):
                        return
                    if gone:
                        cancel.set()
                        return

            threading.Thread(target=watch, daemon=True, name="istos-client-watch").start()
            return done

        def _status_view(self) -> dict:
            with svc.status_lock:
                s = dict(svc.status)
                totals = dict(svc.totals)
            return {"service": "istos", "model": svc.model, "loaded": svc.loaded(),
                    "engine": svc.engine.info.get("engine"), "max_context": svc.context(),
                    "busy": bool(s.get("busy")), "queued": svc.queued(),
                    "uptime_s": int(time.time() - svc.started_at),
                    "images": svc.vision is not None,
                    "encoder_loaded": bool(svc.vision is not None and svc.vision.alive()),
                    "totals": totals}

        def _metrics_view(self) -> dict:
            """Counts, timings and hardware only (no prompts or answers). `live` and `requests` use the field names
            a slow-request monitor reads (state, prompt_read/prompt_total, generated, elapsed_s;
            prompt_read, decode_tok_s, duration_s per finished request)."""
            with svc.status_lock:
                hist = list(svc.history)[-50:]
                s = dict(svc.status)
            now = time.time()
            busy = bool(s.get("busy"))
            progress = getattr(svc.engine, "progress", None) if busy else None
            live = dict(s)
            live.update(queued=svc.queued(),
                        state=("decode" if s.get("generated") else "prefill") if busy else "idle",
                        prompt_total=s.get("prompt_tokens") if busy else None,
                        prompt_read=progress[0] if progress else None,
                        generated=s.get("generated") if busy else None,
                        elapsed_s=round(now - s["started"], 1) if busy and s.get("started") else None)
            return {"service": "istos", "live": live, "requests": hist, "engine": dict(svc.engine.info),
                    "loaded": svc.loaded(), "hardware": hardware.snapshot()}

        # ------------------------------------------------------------ GET
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/api/health"):
                self._json(200, {"status": "ok", "service": "istos", "model": svc.model, "loaded": svc.loaded(),
                                 "max_context": svc.context(), "images": svc.vision is not None})
            elif path in ("/v1/status", "/status"):
                self._json(200, self._status_view())
            elif path == "/metrics":
                self._json(200, self._metrics_view())
            else:
                self._error(404, "not_found", "not found")

        # ------------------------------------------------------------ POST
        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                req = self._body()
                if path == "/v1/chat/completions":
                    self._chat(req)
                elif path in ("/v1/load", "/v1/unload"):
                    if req.get("model") not in (None, svc.model):
                        self._error(404, "not_found", "model not found")
                        return
                    result = svc.load_now() if path == "/v1/load" else svc.unload()
                    self._json(200, {"status": result, **self._status_view()})
                elif path == "/v1/vision/unload":
                    result = svc.vision_unload()
                    self._json(200, {"status": result,
                                     "encoder_loaded": bool(svc.vision is not None and svc.vision.alive())})
                else:
                    self._error(404, "not_found", "not found")
            except ModelBusy as e:
                self._error(409, "model_busy", str(e))
            except StructuredOutputFailed as e:
                self._json(502, {"error": e.body()})
            except EngineNonFinite as e:
                self._error(503, "server_error", str(e))
            except (EngineDied, EngineStarting, EngineStuck, VisionDown) as e:
                self._error(503, "server_error", str(e))
            except ClientGone:
                pass
            except (ValueError, TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:
                self._error(400, "invalid_request_error", str(e) if isinstance(e, ValueError) else
                            f"the request is malformed ({type(e).__name__}: {e})")
            except (ConnectionError, TimeoutError):
                pass
            except Exception as e:  # noqa: BLE001 - a server fault: a 500, never a dropped connection
                LOG.exception("internal error")
                self._error(500, "server_error", f"internal error ({type(e).__name__})")

        def _chat(self, req: dict):
            cancel = threading.Event()
            watching = self._watch(cancel)
            prep = None
            try:
                prep = svc.prepare(req, cancel)
                chunks = svc.chunks(prep, cancel)
                if prep.validator is not None:
                    chunks = validated_chunks(chunks, prep.validator)
                if not req.get("stream"):
                    try:
                        body = collect(chunks)
                    finally:
                        chunks.close()
                    if cancel.is_set():
                        return
                    self._json(200, body)
                    return
                self._stream(chunks, cancel)
            finally:
                watching.set()
                if prep is not None:
                    svc.drop(prep)

        def _stream(self, chunks, cancel):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                self.connection.settimeout(STREAM_WRITE_TIMEOUT_S)
            except OSError:
                pass

            def fail(err: dict):
                try:
                    self.wfile.write(b"data: " + _bytes({"error": err}) + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass

            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        self.wfile.write(b"data: " + _bytes(c) + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                cancel.set()
            except StructuredOutputFailed as e:
                fail(e.body())
            except (EngineDied, EngineStarting, EngineStuck, ModelBusy, VisionDown, ValueError) as e:
                fail({"type": "server_error", "message": str(e)})
            except ClientGone:
                cancel.set()
            except Exception as e:  # noqa: BLE001
                LOG.exception("error in a started stream")
                fail({"type": "server_error", "message": f"the server failed while answering ({type(e).__name__})"})
            finally:
                try:
                    chunks.close()
                except Exception:  # noqa: BLE001 - the stream is over either way
                    pass

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def handle_error(self, request, client_address):
        LOG.debug("connection error from %s", client_address, exc_info=True)


def serve(svc: Service, host: str = "127.0.0.1", port: int = 8131) -> Server:
    return Server((host, port), make_handler(svc))
