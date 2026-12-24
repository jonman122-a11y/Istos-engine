"""A fake Istos engine speaking the serve line protocol, for offline tests (no GPU, no model).

Environment:
  FAKE_SCRIPT  JSON file: {"passes": [[ids...], ...], "mode": "...", "delay": seconds per token}
               passes are played one per GEN/GENI (the last repeats); a pass ends with DONE stop when it holds an
               EOS id (248044/248046), else DONE length.
  FAKE_LOG     file that receives every command line (prompt ids shortened to a count)
  FAKE_STATE   file used by the *_once modes to remember that they already fired
Modes: normal | silent_once (prints nothing after the first GEN) | crash_once (exits on the first GEN) |
       refuse (ERR for every GEN, stays up) | noready (never prints READY) | exit_early (exits before READY)
"""
import json
import os
import sys
import threading
import time

EOS = {248044, 248046}


def log(line):
    path = os.environ.get("FAKE_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def once(tag):
    path = os.environ.get("FAKE_STATE")
    if not path:
        return True
    marker = path + "." + tag
    if os.path.exists(marker):
        return False
    open(marker, "w").close()
    return True


def out(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main():
    script = {}
    if os.environ.get("FAKE_SCRIPT"):
        with open(os.environ["FAKE_SCRIPT"], encoding="utf-8") as f:
            script = json.load(f)
    mode = script.get("mode", "normal")
    delay = float(script.get("delay", 0))
    passes = script.get("passes") or [[248046]]
    log("ARGV " + " ".join(sys.argv[1:4]))
    if mode == "exit_early":
        sys.exit(3)
    out("INFO logit_bias=1 context=4096 engine=fake-1")
    if mode == "noready":
        time.sleep(3600)
    out("READY 4096 stop")
    stop = threading.Event()
    commands = []
    cv = threading.Condition()

    def reader():
        for line in sys.stdin:
            line = line.rstrip("\r\n")
            if line == "STOP":
                log("STOP")
                stop.set()
                continue
            with cv:
                commands.append(line)
                cv.notify()
        with cv:
            commands.append(None)
            cv.notify()

    threading.Thread(target=reader, daemon=True).start()
    n_gen = 0
    while True:
        with cv:
            while not commands:
                cv.wait()
            line = commands.pop(0)
        if line is None or line == "QUIT":
            log("QUIT" if line else "EOF")
            return 0
        head = line.split(" ")
        if head[0] in ("GEN", "GENI"):
            ids = head[-1].split(",")
            log(" ".join(head[:-1]) + f" <{len(ids)} ids>")
            stop.clear()
            if mode == "crash_once" and once("crash"):
                out("ERR simulated crash")
                sys.exit(1)
            if mode == "silent_once" and once("silent"):
                time.sleep(3600)
            if mode == "refuse":
                out("ERR prompt too long for this fake")
                continue
            max_new = int(head[1])
            seq = passes[min(n_gen, len(passes) - 1)]
            n_gen += 1
            out(f"PP {len(ids)} {len(ids)} 5 1000.0")
            produced, finish = 0, "length"
            for t in seq:
                if produced >= max_new:
                    break
                if stop.is_set():
                    finish = "cancel"
                    break
                if delay:
                    time.sleep(delay)
                out(f"T {t}")
                produced += 1
                if t in EOS:
                    finish = "stop"
                    break
            else:
                if stop.is_set():
                    finish = "cancel"
            if finish == "length" and stop.is_set():
                finish = "cancel"
            out(f"DONE {produced} {len(ids)} 5.0 {produced * 2.0:.1f} {finish} 0 0 0")
        elif head[0] == "VRAM":
            out("ERR VRAM needs an engine started with --vram-elastic")
        else:
            out("ERR unknown command")


if __name__ == "__main__":
    sys.exit(main())
