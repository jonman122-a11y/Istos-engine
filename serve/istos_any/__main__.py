"""python -m istos_any --model FILE [--tables FILE] [--mmproj FILE] [--name NAME] [--port 8141] [--max-context 65536] [--gpu 0] [--lazy]

An OpenAI-style chat endpoint on this PC only, with the routes of Istos serve (service.py, ../SERVING.md). One request at a time.
`python -m istos_serve --config FILE` starts it too, when the file says "server": "istos_any" (from_config).
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from istos_serve.vision import VisionEncoder

from .chat import Chat
from .service import DEFAULTS, Engine, Service, serve
from .words import Words, metadata

EXE = Path(__file__).resolve().parents[2] / "build-any/istos-any.exe"
PICTURE_EXE = EXE.with_name("istos-any-picture.exe")
ENCODER_MIB = 2048   # What the picture encoder takes of the card while it runs, on top of --keep-mib.


def pictures(a, cfg: dict) -> VisionEncoder | None:
    """The picture encoder, for --mmproj or the config's vision.mmproj. It starts with the first picture and ends when idle."""
    given = cfg.get("vision") or {}
    mmproj = a.mmproj or given.get("mmproj")
    if not mmproj:
        return None
    encoder = VisionEncoder({"exe": str(a.picture_exe), "mmproj": str(mmproj), "model": str(a.model), "gpu": True,
                             "min_tokens": given.get("min_tokens", 1024), "max_tokens": given.get("max_tokens", 1024),
                             "elastic_idle_s": given.get("elastic_idle_s", 30)}, log=a.log)
    encoder.argv += ["--device", str(a.gpu)]
    return encoder


def engine_args(a, stops, seeing=False) -> list[str]:
    """The command that starts the engine."""
    return [str(a.exe), "--model", str(a.model), *(["--tables", str(a.tables)] if a.tables else []), "--serve", "--max-context",
            str(a.max_context), "--gpu", str(a.gpu), "--stop", ",".join(map(str, stops)), "--keep-mib",
            str(a.keep_mib + (ENCODER_MIB if seeing else 0)),
            *([] if a.kv16 else ["--kv8"]), *a.engine_flag]


def build(a):
    """(service, HTTP server) for the options. Nothing is started."""
    cfg = {**DEFAULTS, **(json.loads(a.config.read_text(encoding="utf-8")) if a.config else {})}
    meta = metadata(a.model)
    words = Words(meta)
    chat = Chat(meta, words)
    if a.mmproj and not chat.qwen4:
        raise SystemExit("--mmproj: this server reads pictures with Qwen4 only")
    vision = pictures(a, cfg) if chat.qwen4 else None
    engine = Engine(engine_args(a, chat.stops, vision is not None), log=a.log, start_tries=a.start_tries, stall_s=float(cfg.get("engine_stall_s", 0)),
                    silence_s=float(cfg.get("engine_silence_s", 300)))
    engine.known_context = a.max_context   # what /health says before the engine has run
    svc = Service(cfg, chat, words, engine, a.name or a.model.stem, vision=vision)
    return svc, serve(svc, a.port)


def from_config(path, cfg: dict, host: str, port: int):
    """(service, HTTP server) for a settings file with "server": "istos_any": the options below stand in it by name, with _ for -.
    So the name of the settings file chooses the engine."""
    if host != "127.0.0.1":
        raise SystemExit(f"host {host}: the general engine's server listens on this PC only (127.0.0.1)")
    given = ["--config", str(path), "--port", str(port), "--model", cfg["model"], "--start-tries", str(cfg.get("start_tries", 3))]
    for key, name in (("exe", "exe"), ("tables", "tables"), ("name", "model_name"), ("picture-exe", "picture_exe"), ("max-context", "max_context"),
                      ("gpu", "gpu"), ("keep-mib", "keep_mib"), ("log", "log")):
        if cfg.get(name) is not None:
            given += ["--" + key, str(cfg[name])]
    given += ["--kv16"] if cfg.get("kv16") else []
    given += [f"--engine-flag={flag}" for flag in cfg.get("engine_flags", ())]
    return build(options().parse_args(given))


def options() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tables", type=Path, help="a second GGUF file whose tensors count as if they were in the model file")
    p.add_argument("--name", help="the model's name in replies and /health (the file's name if not given)")
    p.add_argument("--config", type=Path, help="Istos serve's behaviour keys, for example ../istos-qwen4-live.json")
    p.add_argument("--mmproj", type=Path, help="the file of the picture encoder (Qwen4): the server then reads pictures")
    p.add_argument("--picture-exe", type=Path, default=PICTURE_EXE)
    p.add_argument("--exe", type=Path, default=EXE)
    p.add_argument("--port", type=int, default=8141)
    p.add_argument("--lazy", action="store_true", help="start unloaded: the engine starts with the first request or POST /v1/load")
    p.add_argument("--max-context", type=int, default=65536)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--keep-mib", type=int, default=1024, help="memory to leave free on the card (more with pictures)")
    p.add_argument("--kv16", action="store_true", help="store the context in 16 bits: more exact, twice the memory")
    p.add_argument("--engine-flag", action="append", default=[], metavar="FLAG",
                   help="a switch for the engine itself, written with = so that it is not taken for the server's: --engine-flag=--baseline. May be repeated")
    p.add_argument("--start-tries", type=int, default=1, help="how often the engine is started before a load fails")
    p.add_argument("--log", help="file for the engine's own messages")
    return p


def main():
    a = options().parse_args()
    svc, httpd = build(a)   # The port is taken first: a busy one fails before the model is read.
    svc.vision_idle_loop()
    if not a.lazy:
        threading.Thread(target=svc.load, daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        svc.engine.close()
        if svc.vision is not None:
            svc.vision.shutdown()


if __name__ == "__main__":
    main()
