"""Background diagnostics must neither hide a stall nor turn an idle request wait into one."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for mode, expected in (("busy", 75), ("idle", 0)):
    with tempfile.TemporaryDirectory(prefix="istos-watch-") as folder:
        env = dict(os.environ, QE_LOG="1", QE_LOG_DIR=folder, QE_LOG_LEVEL="info",
                   QE_LOG_STDERR="0", QE_HANG_SECONDS="2")
        result = subprocess.run([sys.argv[1], mode], env=env, timeout=12, capture_output=True)
        if result.returncode != expected:
            raise SystemExit(f"{mode} returned {result.returncode}, expected {expected}")
        if not any(p.stat().st_size for p in Path(folder).glob("istos-*.jsonl")):
            raise SystemExit("No synthetic journal writes observed")
