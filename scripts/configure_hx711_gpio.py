#!/usr/bin/env python3
"""Temporarily enable Orin Nano physical pin 31 as the HX711 clock output.

Preserve all PADCTL fields except input-enable and tristate, following NVIDIA
Jetson.GPIO's output correction. Does not edit boot files or operate valves.
Stop the weighing process first. The change lasts only until reboot.
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="apply the temporary pin 31 output correction")
    args = parser.parse_args()
    model = Path("/proc/device-tree/model").read_text().rstrip("\0")
    if "Orin Nano" not in model:
        parser.error("only the Orin Nano physical pin 31 mapping is supported")
    if not args.apply:
        parser.error("pass --apply to configure the HX711 clock pad")
    # Match the weighing reader's lease; do not reconfigure a running reader.
    import fcntl

    lease_path = Path("/tmp/capsule-hx711-29-31.lock")
    with lease_path.open("r+" if lease_path.exists() else "w+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("stop the weighing process before configuring its clock pad")
        address = 0x2430070
        descriptor = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        try:
            page = address & ~(mmap.PAGESIZE - 1)
            with mmap.mmap(descriptor, mmap.PAGESIZE, flags=mmap.MAP_SHARED,
                           prot=mmap.PROT_READ | mmap.PROT_WRITE, offset=page) as memory:
                offset = address - page
                before = int.from_bytes(memory[offset:offset + 4], "little")
                if before & (1 << 10):
                    parser.error("pin 31 is assigned to SFIO; refusing to change its function")
                after = before & ~((1 << 6) | (1 << 4))
                # Keep a readable audit of this boot's change, without secrets.
                report = Path(__file__).resolve().parents[1] / "data/weighing/gpio-clock-configuration.json"
                created_directory = not report.parent.exists()
                report.parent.mkdir(parents=True, exist_ok=True)
                if created_directory:
                    owner = Path(__file__).resolve().parents[1].stat()
                    os.chown(report.parent, owner.st_uid, owner.st_gid)
                report.write_text(json.dumps({"boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    "physical_pin": 31, "register": hex(address), "before": hex(before), "after": hex(after)}, indent=2) + "\n")
                memory[offset:offset + 4] = after.to_bytes(4, "little")
                actual = int.from_bytes(memory[offset:offset + 4], "little")
                if actual != after:
                    raise RuntimeError(f"Clock pad readback mismatch: {actual:#x} != {after:#x}")
                print(f"Pin 31 clock pad: {before:#010x} -> {actual:#010x}; pin 29 unchanged. Temporary until reboot.")
        finally:
            os.close(descriptor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
