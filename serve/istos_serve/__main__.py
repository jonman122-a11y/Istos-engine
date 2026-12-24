"""python -m istos_serve --config <json> [--host H] [--port P] [--lazy]"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading

from . import __version__
from .engine import child_env, from_config
from .server import serve
from .service import Service
from .tokenizer import Tokenizer
from .vision import VisionEncoder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="istos_serve", description=__doc__)
    ap.add_argument("--config", required=True, help="engine config JSON (Strata-compatible keys)")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--lazy", action="store_true", help="start unloaded: the engine starts with the first request "
                                                        "or POST /v1/load")
    ap.add_argument("--log-level", default=os.environ.get("ISTOS_SERVE_LOG", "INFO"))
    a = ap.parse_args(argv)
    logging.basicConfig(level=a.log_level.upper(), format="[istos-serve] %(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    log = logging.getLogger("istos_serve")
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    host = a.host or cfg.get("host") or "127.0.0.1"
    port = a.port or int(cfg.get("port") or 8131)
    if cfg.get("server") == "istos_any":   # the general engine (../istos_any) behind the same command and settings file
        from istos_any.__main__ import from_config as general
        svc, httpd = general(a.config, cfg, host, port)
        return _run(svc, httpd, log, host, port, a.lazy or cfg.get("lazy_load") is True)
    tok = Tokenizer(cfg["tokenizer"])
    engine = from_config(cfg)
    vision = None
    if cfg.get("vision"):
        vcfg = dict(cfg["vision"])
        env = child_env(cfg)
        if vcfg.get("cuda_device") is not None:
            env = dict(env, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(vcfg["cuda_device"]))
        vision = VisionEncoder(vcfg, cwd=cfg.get("cwd"), env=env, log=cfg.get("log"))
    svc = Service(cfg, tok, engine, vision=vision)
    httpd = serve(svc, host, port)          # bind first: a busy port fails before minutes of loading
    return _run(svc, httpd, log, host, port, a.lazy or cfg.get("lazy_load") is True)


def _run(svc, httpd, log, host, port, lazy) -> int:
    engine, vision = svc.engine, svc.vision
    log.info("istos_serve %s listening on http://%s:%d/v1 (model %s)", __version__, host, port, svc.model)
    if not lazy:
        threading.Thread(target=_load_quietly, args=(svc, log), daemon=True).start()
    else:
        log.info("lazy: the engine starts with the first request")
    svc.vision_idle_loop()

    def stop(*_):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            try:
                signal.signal(sig, stop)
            except (ValueError, OSError):
                pass
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        try:
            engine.close()
        except Exception as e:  # noqa: BLE001 - the job object ends it regardless
            log.warning("engine did not close cleanly: %s", e)
        if vision is not None:
            vision.shutdown()
    return 0


def _load_quietly(svc, log):
    try:
        svc.load()
    except Exception as e:  # noqa: BLE001 - the next request tries again
        log.error("engine start failed: %s", e)


if __name__ == "__main__":
    raise SystemExit(main())
