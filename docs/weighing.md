# Supervised HX711 weighing test

Run the current source and existing camera UI directly on the Jetson:

```bash
.venv/bin/python scripts/test_weighing.py
```

Open **http://127.0.0.1:8002** on the Jetson, or forward port 8002 through SSH.
For direct access from another computer on the same network, launch with
`.venv/bin/python scripts/test_weighing.py --host 0.0.0.0` and open
`http://JETSON_IP:8002` using the Jetson's network address. On another computer,
`127.0.0.1` refers to that computer; it requires SSH port forwarding to reach
the Jetson's loopback listener.
The launcher starts idle, disables solenoids and OceanMES, and does not build
Docker images. It reads HX711 channel A at gain 128, using Jetson.GPIO BOARD
numbering: **DT = physical pin 29**, **SCLK = physical pin 31**. These physical
numbers are mapped internally to Tegra GPIO names so the scale can share
Jetson.GPIO's numbering mode with the Blinka valve library. Jetson.GPIO
is already installed in the Jetson system environment used by this `.venv`.
Use a shared ground and a digital voltage compatible with the Jetson header.
The confirmed wiring uses 3.3 V and a shared Jetson ground.
Local CSI capture uses the project's native GStreamer pipe adapter when the
installed OpenCV wheel lacks GStreamer; no OpenCV or Docker rebuild is needed.

Release cameras from the older application before starting camera inference.
If Docker requires sudo, run the following in your terminal, using the container
name reported by `sudo docker ps`:

```bash
sudo bash scripts/pause_jetson_container.sh CONTAINER_NAME
```

This tags the container's exact image with a timestamped `yolo-capsule:archive-*`
reference, then stops the container. It keeps the old container and image.
The tag preserves a local image reference; it is not an exported backup file.
Add `--disable-restart` only if you also want to change its Docker restart policy
to `no`. A separate systemd startup service, if present, must be handled separately.

## Calibrate and test

1. Empty the chamber. Click **Zero empty chamber**.
2. Place a known calibration mass on the scale. Enter its actual mass in grams
   and click **Calibrate with known mass**.
3. Remove the calibration mass and click **Zero empty chamber** again.
4. In **Settings**, select the local model file and camera settings, then click
   **Apply and refocus** to start inference. Docker paths such as `/app/models/...`
   do not apply to the local launcher.
5. Place capsules in the chamber and wait for stable readings. Click
   **Save weight with current scan**.

Screwdriver bits can be used as a calibration load: weigh the bits together on
the separate digital scale and enter that measured total in grams. Do not use
a nominal weight for the bits. Keep the load still through calibration.

Both cameras see the same chamber. Saving always requires **matching counts
from both cameras**, with a fresh inference from each after the stable weight
window. The UI shows the two counts and their handshake state. It never sums
the views. A mismatch waits for agreement for up to 15 seconds; a persistent
mismatch fails the measurement. The scale must remain stable during that wait.

The saved average is `total_weight_grams / capsule_count`, including every
capsule in the agreed count, including defects. A zero count, nonpositive net
weight, stale/missing inference, ADC saturation, timeout, or unstable weight
prevents saving. Records include the per-camera counts, inference timestamps,
raw reading, tare, calibration factor, total grams, and average grams.
They are appended and flushed to `data/weighing/measurements.jsonl`.
Calibration is saved atomically to `data/weighing/calibration.json`.
Tare is never restored across restarts.
Good/defect totals are shown only when the two views also agree on those class
counts; the individual camera results remain visible.

## Normal passes after initial calibration

Calibration is a one-time setup. The saved counts-per-gram factor and original
reference mass are loaded again after restart. Both manual and automatic
zeroing change only the empty-chamber offset; they do not rewrite calibration.
For normal passes, remove the capsules and use **Zero empty chamber**. The
automatic cycle also zeroes after discharge.

For a later check, first zero the empty chamber, place the original reference
mass back on the scale, and choose **Check saved reference**. The UI shows
expected grams, measured grams and the difference. This check does not change
the calibration factor or zero. Remove the reference before the next pass.
The calibration form is under **Initial calibration / replace saved calibration**;
only use replacement when intentionally calibrating again.

The current, saved-total and average weights are displayed to two decimal
places in grams. Recorded measurements retain the original calculation
precision. The chart shows the last 60 seconds of current net weight, updates
once per second and clears when the scale is zeroed. History is limited to
61 points in each browser; no chart history is stored or computed on the
Jetson. It uses the small `/weighing/stats` response, pauses in hidden tabs,
and draws only while the chart is expanded. There is no chart library or
continuous animation.

For inference using the native GStreamer fallback, surplus frames are dropped
before CPU color conversion and pipe transfer. The sensor still captures at
the requested rate and resolution; inference receives at most five fresh
frames per second per camera. The model and inference resolution are retained.
The collector's capture path keeps its existing frame rate.

Test defaults are a five-second settling interval followed by ten new samples,
with at most 0.02 g peak-to-peak variation and a 15-second operation timeout.
Tune these against the mechanism before relying on measurements:

```bash
.venv/bin/python scripts/test_weighing.py --stability-grams 0.01
```

## Automatic weighing cycle

To run supervised cycles with the real valves, stop the manual test process
first and launch:

```bash
.venv/bin/python scripts/test_weighing.py --cycle
```

For the temporary service started during development, stop it with
`systemctl --user stop capsule-weighing-test` before launching another process.
The script uses the existing solenoid defaults (I2C bus 7, address 0x20,
intake channel 0, discharge channel 1); existing `CAPSULE_SOLENOID_*` environment
variables can override those settings. It does not source `.env.jetson`.

The cycle stays blocked until the scale is calibrated. Start camera inference
with the UI settings once calibration is complete and the calibration mass
has been removed. A calibration performed after inference started requires
applying the settings again to start the cycle.

Each cycle performs the following:

1. Both cameras confirm the empty chamber; settle for five seconds and tare.
2. Open intake for the existing intake duration (default two seconds), then close.
3. Settle for five seconds and inspect for the configured inspection window
   (default 30 seconds).
4. Read ten fresh stable scale samples, obtain fresh matching counts from both
   cameras, and durably save total weight, count and average.
5. Open discharge (default three seconds), then close.
6. Settle for five seconds. Both cameras must confirm empty and the scale must
   return within the stability tolerance of its previous zero before re-taring.
7. Run the existing cooldown (default 120 seconds), then repeat.

Calibration failure, unstable weight, count mismatch, stale inference or a
recording failure holds both valves inactive. An interruption after admission
requires clearing the chamber and a successful manual **Zero empty chamber**
before another cycle. A durable `data/weighing/chamber-state.json` marker
preserves this requirement across process restarts. Stop the cycle before
using manual scale controls. When cameras are running, manual tare also
requires both views to confirm empty; with inference stopped, the operator
must verify that the chamber is empty.

## Simulated scale

```bash
.venv/bin/python scripts/test_weighing.py --demo --port 8003
```

This simulates only the scale; camera inference still uses real cameras and the
configured model. The UI includes a simulated load input. Set 0 g and zero,
set 5 g and calibrate with a known mass of 5 g, return to 0 g and zero again,
then set a capsule load. Demo files are isolated in `data/weighing-demo/` and
never replace hardware calibration or measurements. Demo mode cannot drive
real valves; the launcher rejects combining `--demo` and `--cycle`.

## Hardware diagnostics

`HX711 not ready` means DT stayed high until the timeout. Check power, shared
ground, physical pin numbering, channel A wiring and header pin configuration.
No grams are fabricated if the ADC is unavailable. Overlong clock pulses are
discarded and the ADC is reset; Linux scheduling and GPIO overhead can affect
this interface, so verify it while inference is running.

For this Orin Nano, a read-only pad-configuration diagnostic is available:

```bash
sudo python3 scripts/diagnose_hx711.py
```

It reads the pin 29/31 PADCTL registers and reports input/tristate flags without
changing configuration. A GPIO line can be requested as an output while its
pad remains tristated, preventing the SCLK waveform reaching the ADC. Share
the diagnostic output before changing pin configuration.

On this device, pin 31 was confirmed as `0x00000058` (input/tristated).
The temporary correction applied during testing changes it to `0x00000008`
(output enabled), preserving its other fields and leaving pin 29 unchanged.
After a reboot, reapply the correction while the weighing process is stopped:

```bash
systemctl --user stop capsule-weighing-test
sudo python3 scripts/configure_hx711_gpio.py --apply
.venv/bin/python scripts/test_weighing.py
```

The correction does not edit boot configuration. It records the register values
and boot ID in `data/weighing/gpio-clock-configuration.json`.

The clock high/low pair uses a small native helper to avoid Python thread
handoffs between GPIO writes during inference. It uses the same GPIO handle
owned by Jetson.GPIO, checks each pulse against the 50 µs limit, and discards
and resets an interrupted conversion. The first hardware run compiles
`src/capsule_yolo/hx711_clock.c` with the installed system `cc` into the ignored
`data/weighing/native/` cache. No Docker image or Python dependency is built.
If `cc` is missing on another Jetson, install the system `build-essential` package.

Protocol references: [AVIA HX711 datasheet](https://cdn.sparkfun.com/datasheets/Sensors/ForceFlex/hx711_english.pdf)
and [NVIDIA Jetson.GPIO](https://github.com/NVIDIA/jetson-gpio).
The diagnostic addresses and bit interpretation follow NVIDIA's
[pin mapping](https://github.com/NVIDIA/jetson-gpio/blob/master/lib/python/Jetson/GPIO/gpio_pin_data.py)
and [PADCTL checks](https://github.com/NVIDIA/jetson-gpio/blob/master/lib/python/Jetson/GPIO/gpio_cdev.py).

Run the hardware-independent checks with `bash scripts/run_tests.sh`.
The dependency-free browser-script test can also be run with
`node tests/test_weighing_ui.js` when Node is available.
