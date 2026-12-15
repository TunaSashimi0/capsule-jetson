#!/usr/bin/env python3
"""Read Orin Nano HX711 pad configuration without changing pins or registers.

Addresses and bit meanings follow NVIDIA Jetson.GPIO's gpio_pin_data.py and
gpio_cdev.PadCtlRegister. Run with system Python and sudo for /dev/mem access.
"""
from __future__ import annotations

import mmap
import os
from pathlib import Path


def main() -> int:
    model = Path("/proc/device-tree/model").read_text().rstrip("\0")
    print(f"Board: {model}")
    if "Orin Nano" not in model:
        print("This diagnostic only supports the Orin Nano header mapping.")
        return 1
    try:
        descriptor = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
    except PermissionError:
        print("Read access requires sudo: sudo python3 scripts/diagnose_hx711.py")
        return 1
    try:
        for pin, address, signal in ((29, 0x2430068, "DT / PQ.05"), (31, 0x2430070, "SCLK / PQ.06")):
            page = address & ~(mmap.PAGESIZE - 1)
            with mmap.mmap(descriptor, mmap.PAGESIZE, flags=mmap.MAP_SHARED,
                           prot=mmap.PROT_READ, offset=page) as memory:
                offset = address - page
                value = int.from_bytes(memory[offset:offset + 4], "little")
            is_input = bool(value & (1 << 6))
            tristate = bool(value & (1 << 4))
            gpio = not bool(value & (1 << 10))
            print(f"Pin {pin} ({signal}): register 0x{address:08x} = 0x{value:08x}; GPIO={gpio}, input-enabled={is_input}, tristate={tristate}")
            if pin == 29 and not is_input:
                print("  DT input is not enabled in the pad configuration.")
            if pin == 31 and tristate:
                print("  SCLK pad is tristated; setting GPIO output alone may not drive the header pin.")
        print("Read-only diagnostic complete; no register was written.")
    finally:
        os.close(descriptor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
