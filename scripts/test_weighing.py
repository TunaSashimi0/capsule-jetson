#!/usr/bin/env python3
"""Run the current HX711/inference UI locally; valves require --cycle."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--demo", action="store_true", help="simulate the scale only; camera inference remains real")
    parser.add_argument("--cycle", action="store_true", help="enable real automatic valve cycles after calibration and starting inference in the UI")
    parser.add_argument("--settle-seconds", type=float, default=5.0, help="settling interval after valve motion (default 5s)")
    parser.add_argument("--stability-grams", type=float, default=0.02, help="maximum peak-to-peak sample variation (default 0.02g; tune on the device)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.settle_seconds <= 0 or args.stability_grams <= 0:
        parser.error("settling and stability must be positive")
    if args.demo and args.cycle:
        parser.error("--demo cannot operate real valves")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    os.chdir(root)
    # Match the project's test runner workaround for this Jetson PyTorch wheel.
    # The dynamic linker reads LD_LIBRARY_PATH at exec, so re-exec before torch.
    cudss = next((root / ".venv").glob("lib/python*/site-packages/nvidia/*/lib/libcudss.so.0"), None)
    if cudss is not None:
        library_path = os.environ.get("LD_LIBRARY_PATH", "")
        if str(cudss.parent) not in library_path.split(":"):
            os.environ["LD_LIBRARY_PATH"] = str(cudss.parent) + (":" + library_path if library_path else "")
            os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    storage = root / "data" / ("weighing-demo" if args.demo else "weighing")
    os.environ.update({
        "CAPSULE_START_IDLE": "true",
        "CAPSULE_SOLENOID_ENABLED": str(args.cycle).lower(),
        "OCEANMES_ENABLED": "false",
        "OCEANMES_START_INFERENCE_WHEN_CONFIGURED": "false",
        "CAPSULE_WEIGHING_ENABLED": "true",
        "CAPSULE_WEIGHING_DEMO": str(args.demo).lower(),
        "CAPSULE_HX711_DT_PIN": "29", "CAPSULE_HX711_SCK_PIN": "31",
        "CAPSULE_WEIGHING_COUNT_MODE": "consensus",
        "CAPSULE_WEIGHING_SETTLE_SECONDS": str(args.settle_seconds),
        "CAPSULE_WEIGHING_STABILITY_GRAMS": str(args.stability_grams),
        "CAPSULE_WEIGHING_CALIBRATION": str(storage / "calibration.json"),
        "CAPSULE_WEIGHING_RECORDS": str(storage / "measurements.jsonl"),
    })
    print(f"Weighing UI: http://{args.host}:{args.port} · {'SIMULATED SCALE' if args.demo else 'HX711 pins 29/31'}", flush=True)
    print("Automatic valves enabled; calibration required." if args.cycle else "Valves are disabled.", flush=True)
    print("Inference starts when you apply the UI settings. Both cameras must agree on the capsule count. Ctrl+C stops the test.", flush=True)
    import uvicorn

    uvicorn.run("src.app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
