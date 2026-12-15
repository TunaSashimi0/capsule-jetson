"""Build/load the tiny GPIO clock helper locally, without Python packages."""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import uuid
from pathlib import Path


def load_clock():
    source = Path(__file__).with_name("hx711_clock.c")
    fingerprint = hashlib.sha256(source.read_bytes() + platform.machine().encode()).hexdigest()[:16]
    cache = source.parents[2] / "data/weighing/native"
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f"hx711-clock-{fingerprint}.so"
    if not library.exists():
        compiler = shutil.which("cc")
        if compiler is None:
            raise RuntimeError("HX711 clock helper needs the system C compiler (cc); install build-essential")
        pending = cache / f".{library.name}.{uuid.uuid4().hex}.tmp"
        try:
            result = subprocess.run(
                [compiler, "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(source), "-o", str(pending)],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode:
                raise RuntimeError(f"HX711 clock helper compilation failed: {result.stderr.strip()}")
            os.replace(pending, library)
        finally:
            pending.unlink(missing_ok=True)
    native = ctypes.CDLL(str(library))
    native.hx711_clock_pulse.argtypes = [ctypes.c_int]
    native.hx711_clock_pulse.restype = ctypes.c_int
    return native
