"""A fake image encoder speaking strata-vision's line protocol: READY; ENC <img> <out> -> OK <n> (writes an SVE1
record with n = 4 tokens, nx = ny = 2, n_embd = 8); a file that is not a PNG/JPEG/BMP/GIF -> ERR; QUIT."""
import os
import struct
import sys

FAKE_LOG = os.environ.get("FAKE_VISION_LOG")


def log(line):
    if FAKE_LOG:
        with open(FAKE_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def main():
    log("START " + " ".join(sys.argv[1:]))
    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "QUIT":
            log("QUIT")
            return 0
        if parts[0] == "ENC" and len(parts) == 3:
            data = open(parts[1], "rb").read()
            if not (data[:4] == b"\x89PNG" or data[:3] == b"\xff\xd8\xff"):
                sys.stdout.write("ERR not an image\n")
            else:
                n, nx, ny, emb = 4, 2, 2, 8
                with open(parts[2], "wb") as f:
                    f.write(struct.pack("<5i", 0x31455653, n, nx, ny, emb))
                    f.write(struct.pack(f"<{n * emb}f", *([0.5] * (n * emb))))
                log("ENC")
                sys.stdout.write(f"OK {n}\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
