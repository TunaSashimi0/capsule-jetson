# YOLO Capsule Counter

This project trains and runs a YOLO11-OBB capsule detector for edge-device testing. The current dataset has two oriented-bounding-box classes: `capsule_defect` (class 0) and `capsule_good` (class 1).

Codebase documentation:

- [Architecture and operations](docs/architecture.md)
- [Production-readiness audit and recommended next steps](docs/production-readiness.md)

The current build is intended for controlled development and supervised trials on a trusted network. Read the production-readiness document before exposing the API or enabling unattended solenoid control.

## Collect training images from both cameras

Use the dedicated camera interface to collect images on the Jetson and train on
your SSH client/host machine. It provides two live previews, a **Capture both
cameras** button (also Space), and timed capture with an interval and pair limit.
It runs independently of YOLO, solenoid control, and OceanMES.

### Run the collector in Docker

From your SSH terminal on the Jetson, run as your normal user:

```bash
bash scripts/relaunch_collector_docker.sh
```

This builds `yolo-capsule:collector` with the current source, then stops the local
collector and the existing `yolo-capsule` counter container to release the cameras.
It launches the `capsule-collector` container and waits for both cameras to become
ready. It requests sudo authentication in your terminal if Docker requires it.
The existing image captures and tuning settings remain in the bind-mounted
`data/captures/` directory. The UI continues to use **http://localhost:8001**
through SSH port forwarding. Both live feeds, capture controls and tuning controls
are on that page.

The deployment uses `compose.collector.yml` and the same Jetson Dockerfile as
the counter, with a collector-specific command and camera-readiness health check.
To inspect or stop it:

```bash
sudo docker compose --env-file .env.jetson -f compose.collector.yml ps
sudo docker compose --env-file .env.jetson -f compose.collector.yml logs --tail=50
sudo docker compose --env-file .env.jetson -f compose.collector.yml stop
```

### Run directly on the Jetson

On the Jetson, release the cameras by stopping inference in the existing counter
UI, or run this if the counter is listening on port 8000:

```bash
curl -fsS -X POST http://127.0.0.1:8000/stop
```

Then start the collector from the repository root using the existing environment:

```bash
.venv/bin/python -m src.collector.main
```

To keep collection available independently of the terminal, run it as a
transient user service instead (do not also run the foreground command):

```bash
systemd-run --user --unit=capsule-collector --collect \
  --working-directory="$PWD" --property=TimeoutStopSec=20s \
  "$PWD/.venv/bin/python" -m src.collector.main

# Status, logs, and shutdown:
systemctl --user status capsule-collector
journalctl --user -u capsule-collector -n 50
systemctl --user stop capsule-collector
```

This does not install a boot service. Restart it after a reboot; whether a user
service survives the last SSH logout depends on the machine's user-manager setup.

On your **host/training machine**, open an SSH tunnel (replace `JETSON_HOST` with
the same hostname or IP you use to SSH into this Jetson):

```bash
ssh -N -L 8001:127.0.0.1:8001 tuna@JETSON_HOST
```

Open **http://localhost:8001** in your host's browser. VS Code Remote SSH users
can instead forward port **8001** in the Ports panel.

Choose a session name, then capture individual pairs or start timed capture.
The default is one pair every 2 seconds, stopping after 100 pairs (200 images).
Set the limit to 0 to continue until stopped. **Timed capture runs on the Jetson
and continues when the browser closes.** The Stop button waits for the current
pair to finish. Camera failures and low disk space stop timed capture visibly.

Images are saved at the camera's capture resolution (default **3280 × 2464**),
with JPEG quality 97 and no detection overlays. Only the browser previews are
resized. Each pair is committed as a directory after both images and metadata
have been written:

```text
data/captures/<session>/<UTC timestamp + unique ID>/
  <ID>_camera-1.jpg
  <ID>_camera-2.jpg
  metadata.json
```

Metadata records source, actual dimensions, frame receive timestamps, and the
time difference between the two frames. These are the latest frames from two
independent streams, **not hardware-synchronized stereo exposures**. Frame
timestamps represent receipt by the application, not sensor exposure time.
Existing captures survive restarts; the UI counters measure the current run.
If power is lost during a write, a hidden `.pending-*` directory may remain;
completed pairs have no such prefix. Generated captures are excluded from Git
and Docker build contexts.

Stop timed capture, then copy to your **host/training machine**:

```bash
rsync -av --progress --exclude='.pending-*' tuna@JETSON_HOST:/home/tuna/capsule-jetson/data/captures/ ./training-captures/
```

The copy is repeatable and keeps the Jetson originals. Annotate the JPEGs on the
host before training; these captures do not contain bounding-box labels. Keep
both lenses and adjacent frames from each collection session in the same
train/validation/test split to avoid near-duplicate leakage.

The collector defaults to CSI sources `csi:0` and `csi:1`, 21 fps capture, fixed
17 ms exposure, high-quality ISP edge enhancement, and one autofocus pass when
each camera opens. Per-camera imaging settings are saved in
`data/captures/.imaging-settings.json`. Both cameras use 17 ms exposure at 1×
analog/digital gain for reflective capsules; the earlier 40 ms chamber-only
setting overexposed the capsule surfaces. It retries failed
cameras every five seconds. An autofocus failure is shown beside that lens;
inspect sharpness before gathering a batch. To preserve the current lens focus,
pass `--no-autofocus`. Both cameras must be fresh before a pair can be saved.
Stop the collector with Ctrl+C before restarting inference in the counter UI.

Useful options:

```bash
# Different storage disk or capture mode (choose a camera-supported mode):
.venv/bin/python -m src.collector.main --output /path/to/captures --width 1920 --height 1080 --fps 30

# USB cameras:
.venv/bin/python -m src.collector.main --source 0 --secondary-source 1 --no-autofocus

# Try the UI without cameras; synthetic images go to data/capture-demo/:
.venv/bin/python -m src.collector.main --demo --width 640 --height 480
```

The local environment needs FastAPI, Uvicorn, NumPy, and OpenCV, already present
in this project's `.venv`. CSI capture uses the existing OpenCV GStreamer backend
when available, or the native `gst-launch-1.0` pipeline on Jetson when the OpenCV
wheel lacks GStreamer. No new Python packages or model weights are needed.
Keep a single collector process; multiple camera owners will conflict. The
service listens only on loopback by default for access through SSH.

### Tune lighting and focus for surface defects

Each camera has independent exposure/gain, manual focus, ISP noise reduction,
ISP edge enhancement, gamma and local contrast (CLAHE) controls. Click the capsule
in the preview to place the focus region, select its size, then use **Apply &
refocus region**. Use **Full-resolution original** and **Focus region** to judge
small defects; a resized live preview cannot show every sensor pixel. The displayed
brightness, clipped-pixel percentages and sharpness are measured on the original
selected region. Sharpness is a relative focus aid, not a defect score.

Exposure 0 enables automatic exposure; analog gain then caps the permitted gain.
For consistent training capture, choose fixed exposure and gain once the lighting
is set. Exposure must fit inside the frame period. Longer exposures need a stationary
capsule; moving capsules need shorter exposures and more physical light.

Temporal noise reduction defaults to off; ISP edge enhancement defaults to
**High quality** (mode 2). Gamma defaults to 1 and CLAHE defaults to off.
Gamma above 1 brightens the preview; CLAHE adds local contrast. These software
enhancements affect the preview and the optional **Enhanced view**. Enable **Save
enhanced JPEG copies alongside originals** to save additional `_enhanced.jpg`
files; original JPEGs always remain. Metadata records both acquisition settings
and processing parameters. Do not import originals and enhanced copies as
independent train/test examples. Preview processing occurs after resizing; inspect
the full-resolution enhanced view to evaluate the processing used for saved copies.

An autofocus warning indicates little change in sharpness across the focus scan;
place a visible textured capsule or target in the region and repeat. An empty
inspection chamber is not sufficient to validate capsule-surface focus.
See [camera verification and tuning notes](docs/camera-tuning.md) for measurements,
source mapping, and lighting considerations.

## Current Dataset

The source labels are expected at:

```text
labeled_data/
  images/
  labels/
  classes.txt
  notes.json
```

The current OBB data audit found 325 images, 325 matching label files, and 460 labeled capsule boxes (235 defect and 225 good).

## Environment

Python 3.10 or 3.11 is recommended for the ML stack. A fresh machine needs Git,
Git LFS, Python with `venv` support, and the OpenGL/GLib runtime libraries used
by OpenCV. On Ubuntu/Debian, install them with:

```bash
sudo apt update
sudo apt install -y git git-lfs python3 python3-venv python3-pip libgl1 libglib2.0-0
git lfs install
```

Clone the repository and fetch the LFS-backed source images:

```bash
git clone <repository-url> capsule-jetson
cd capsule-jetson
git lfs pull
```

Create and activate a virtual environment on Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Or on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.shared.txt` exactly pins the application dependencies used by
both local Python and Docker. `requirements.txt` includes that shared lock plus
the local/desktop PyTorch, torchvision, and OpenCV builds. Those three packages
are platform-specific: the Jetson image retains NVIDIA's CUDA-enabled PyTorch
and system GStreamer-enabled OpenCV instead of replacing them with generic
wheels.

Verify that an existing local environment matches the shared application lock:

```bash
.venv/bin/python scripts/verify_dependency_versions.py requirements.shared.txt
```

When the shared lock changes, update the local application layer with:

```bash
.venv/bin/python -m pip install --upgrade -r requirements.shared.txt
```

## Run Tests in the Local Environment

After activating the virtual environment, run the hardware-independent suite from the repository root:

```bash
scripts/run_tests.sh
```

The wrapper invokes `.venv/bin/python` directly, so activation is optional. It also locates a venv-bundled `libcudss.so.0` when a CUDA PyTorch wheel did not record that library directory in its runtime search path. To use another interpreter:

```bash
CAPSULE_TEST_PYTHON=/path/to/python scripts/run_tests.sh
```

Do not install a generic PyTorch wheel over NVIDIA's Jetson build to resolve a loader error. Unit tests do not replace the target-device checks listed in the [production-readiness audit](docs/production-readiness.md).

## Repository Data and Models

The canonical `labeled_data/` dataset is versioned because it is required to
rebuild the prepared splits and train on a fresh checkout. Its 157 source images
(about 531 MiB total) are stored through Git LFS; labels, class names, and
metadata are ordinary Git files. Run `git lfs pull` after cloning.

When publishing or refreshing the dataset, install Git LFS before staging it,
then verify that the images are represented as LFS objects:

```bash
git lfs install
git add .gitattributes
git add --renormalize labeled_data/images
git add labeled_data
git lfs status
```

The following are reproducible or machine-specific and are intentionally not
committed:

- `data/prepared/`, which is regenerated from `labeled_data/`.
- `datasets/`, which contains datasets downloaded automatically by Ultralytics.
- `runs/`, which contains training and validation output.
- PyTorch checkpoints and ONNX, TensorRT, TorchScript, TFLite, MNN, and similar
  model exports.

Ultralytics downloads the requested base checkpoint (for example,
`yolo11s-obb.pt`) on the first training run. Trained weights stay local under
`models/trained/`; store deployable weights in release or artifact storage if
they need to be shared between machines.

## Prepare Dataset

```powershell
python -m src.capsule_yolo.prepare_dataset
```

This creates:

```text
data/prepared/images/train
data/prepared/images/val
data/prepared/images/test
data/prepared/labels/train
data/prepared/labels/val
data/prepared/labels/test
```

## Train

For the prepared good/bad dataset, reviewed 1280 x 1280 FP16 training settings,
and manual terminal commands, see [binary capsule training](docs/binary-training.md).

```powershell
python -m src.capsule_yolo.train --model yolo11s-obb.pt --epochs 100 --imgsz 1280 --batch 4 --workers 0 --device 0 --name capsule_yolo11s_obb --output-model models/trained/capsule_yolo11s_obb_best.pt
```

CUDA training uses automatic mixed precision by default (`--amp`), retaining
FP32 master weights while running eligible operations in FP16. Use `--no-amp`
only for precision troubleshooting.

The YOLO run artifacts will be written under:

```text
runs/train/capsule_yolo11s_obb/weights/
```

After training, `best.pt` is copied to the deployable path tracked through Git
LFS:

```text
models/trained/capsule_yolo11s_obb_best.pt
```

## Validate

```powershell
python -m src.capsule_yolo.validate --model models/trained/capsule_yolo11s_obb_best.pt --device 0
```

## Export FP16

FP16 export is the default. Create a portable FP16 ONNX model with:

```powershell
python -m src.capsule_yolo.export_model --format onnx --device 0
```

Build TensorRT engines on the target NVIDIA device because engine files are
specific to its TensorRT/CUDA stack:

```bash
python -m src.capsule_yolo.export_model --format engine --device 0
```

Use `--no-half` only when an FP32 export is explicitly required.

## Run Video Counter

Use a webcam:

```powershell
python -m src.capsule_yolo.infer_video --model models/trained/capsule_yolo11s_obb_best.pt --source 0 --device 0
```

Use a video file:

```powershell
python -m src.capsule_yolo.infer_video --model models/trained/capsule_yolo11s_obb_best.pt --source data/samples/test_video.mp4 --device 0
```

## Run Basic UI

```powershell
uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```

Then open:

```text
http://localhost:8000
```

The UI streams annotated video and shows live capsule count, FPS, model path, confidence threshold, source, average OBB dimensions, average rotation, and a per-capsule measurement table.

The camera controls expose capture resolution, exposure, analog gain, and ISP
digital gain independently from `CAPSULE_IMGSZ`. For shiny capsules, start at
8000 microseconds with both gains at 1.0, then tune toward mean luma 80–140
while keeping reported clipping below 0.5%. Unsupported USB camera controls may
be ignored by their backend.


## CUDA Smoke Test

For a quick Jetson GPU check without committing a model, run a short 3-epoch smoke test:

```bash
.venv/bin/yolo obb train model=yolo11n-obb.pt data=configs/data/capsule.yaml epochs=3 imgsz=1280 batch=4 workers=0 device=0 project=runs/train name=cuda_smoke_3ep exist_ok=True
.venv/bin/yolo obb predict model=runs/obb/runs/train/cuda_smoke_3ep/weights/best.pt source=data/prepared/images/test imgsz=1280 device=0 save=False
```

The output should report `CUDA:0 (Orin, ...)` and nonzero `GPU_mem` during training.

## Jetson Edge Deployment

This project includes a Jetson-oriented Docker setup for running the FastAPI video counter with NVIDIA's container runtime. Use this path for repeatable edge deployment because the PyTorch/CUDA/OpenCV stack is tightly coupled to the Jetson L4T/JetPack release.

First make sure the current user can access Docker. If `docker info` reports a socket permission error, add the user to the Docker group and start a new login session:

```bash
sudo usermod -aG docker $USER
```

Create an environment file from the example and choose an NVIDIA `l4t-pytorch` base image that matches the device's `/etc/nv_tegra_release` value:

```bash
cp .env.jetson.example .env.jetson
cat /etc/nv_tegra_release
```

Then edit `.env.jetson` and set `JETSON_BASE_IMAGE` to the matching image tag from NVIDIA NGC. This device currently runs JetPack 6.2.2 / Jetson Linux 36.5 (`R36 REVISION 5.0`) with kernel `5.15.185-tegra`, so use an R36.5-compatible image.

Build and run the container with plain Docker:

```bash
scripts/build_jetson_image.sh .env.jetson
scripts/run_jetson_container.sh .env.jetson
```

If Docker Compose v2 is installed, the Compose file is also available:

```bash
docker compose --env-file .env.jetson -f compose.jetson.yml up --build
```

Open the UI from another machine on the same network:

```text
http://<jetson-hostname-or-ip>:8000
```

Useful `.env.jetson` settings:

```text
CAPSULE_MODEL=/app/models/trained/capsule_yolo11s_obb_best.pt
CAPSULE_SOURCE=csi:0
CAPSULE_SECONDARY_SOURCE=csi:1
CAPSULE_DEVICE=0
CAPSULE_IMGSZ=1280
CAPSULE_CAPTURE_WIDTH=3280
CAPSULE_CAPTURE_HEIGHT=2464
CAPSULE_CAPTURE_FPS=21
CAPSULE_EXPOSURE_US=8000
CAPSULE_ANALOG_GAIN=1.0
CAPSULE_DIGITAL_GAIN=1.0
CAPSULE_HALF=true
CAPSULE_PREVIEW_WIDTH=1280
CAPSULE_PREVIEW_FPS=2
CAPSULE_PREVIEW_JPEG_QUALITY=84
CAPSULE_AUTOFOCUS=true
```

Camera source values:

```text
CAPSULE_SOURCE=csi:0   # Jetson CSI / Argus cam0
CAPSULE_SECONDARY_SOURCE=csi:1  # Jetson CSI / Argus cam1
CAPSULE_SOURCE=cam0    # Alias for csi:0
CAPSULE_SOURCE=0       # USB/V4L2 camera at /dev/video0
CAPSULE_SOURCE=gst:<pipeline>  # Custom GStreamer pipeline
```

CSI sources require an OpenCV build with GStreamer enabled. On Jetson, prefer the system `python3-opencv` package or the provided Jetson container path; generic `opencv-python` wheels often do not include GStreamer support. The dual web worker captures each IMX219 independently at 3280×2464, feeds each native frame to the 1280-pixel YOLO model, and scales only the annotated browser preview. It does not stitch the cameras into a lower-resolution inference image. Preview rendering is demand-driven and runs in a separate bounded worker: with no browser connected it does no drawing or JPEG encoding, and when viewed it drops stale frames instead of delaying inference.

### Configure Jetson CSI Camera Hardware

On the Orin Nano Developer Kit, CSI cameras need a matching boot-time device-tree overlay. A Raspberry Pi Camera Module v2 / NoIR-style camera usually uses the IMX219 overlay; the HQ camera usually uses IMX477. The IR/NoIR detail does not change the overlay when the image sensor is still IMX219.

For a single IMX219 camera on CAM0/connector A, run:

```bash
sudo mkdir -p /boot/dtb
sudo cp /boot/tegra234-p3768-0000+p3767-0005-nv.dtb /boot/dtb/
sudo python3 /opt/nvidia/jetson-io/config-by-hardware.py -n 2="Camera IMX219-A"
sudo reboot
```

The `/boot/dtb` copy is needed on this R39.2 image because Jetson-IO searches `/boot/dtb`, while the packaged DTBs are installed directly under `/boot`.

If the camera is plugged into the other CSI connector, use `C` instead of `A`. For an IMX477/HQ camera, use `imx477 A` or `imx477 C`. After reboot, verify Argus can see the camera:

```bash
gst-launch-1.0 nvarguscamerasrc sensor-id=0 num-buffers=1 ! fakesink
```

If that probe reports `No cameras available`, power down and check the ribbon orientation, connector seating, and whether the camera sensor matches the selected overlay.

### Dual Arducam IMX219-AF cameras

This Jetson uses two B0181-style IMX219-AF modules: Argus sensor 0 / CAM A has its focus actuator on I2C bus 10, and sensor 1 / CAM C uses bus 9. Configure the validated dual overlay with:

```bash
scripts/configure_imx219_dual.sh check
sudo scripts/configure_imx219_dual.sh install
sudo reboot
```

After reboot, the web app opens both native 3280×2464 modes and autofocuses each live stream before starting inference. Docker receives `/dev/i2c-9` and `/dev/i2c-10` so the app can send the Arducam 10-bit focus commands while the camera rails are powered. Autofocus status, final position, and the measured sharpness range appear below each view.

To validate both cameras and focus motors independently of the web app:

```bash
sudo scripts/test_imx219_autofocus.py
```

The default `CAPSULE_IMGSZ=1280` matches the trained TensorRT engine. Native capture resolution remains 3280×2464 until YOLO preprocessing. `CAPSULE_PREVIEW_WIDTH`, `CAPSULE_PREVIEW_FPS`, and `CAPSULE_PREVIEW_JPEG_QUALITY` affect only the browser preview. A larger inference size requires a model or TensorRT engine exported for that size.

### MCP23017/MCP23008 solenoid cycle

The web process can control an MCP23017 or MCP23008 through the
[Adafruit MCP230xx CircuitPython library](https://docs.circuitpython.org/projects/mcp230xx/en/latest/).
The controller waits until every configured camera is actively producing inference results, then runs this repeating sequence:

```text
t=0s     channel 0 on; begin the inference inspection window
t=2s     channel 0 off; inference continues
t=30s    channel 1 on, only if every camera inferred during the window
t=33s    channel 1 off; all configured outputs reset inactive
t=153s   120-second cooldown ends and the next cycle may begin
```

If inference stops, a camera stalls, the app stops, or the I2C worker raises an error, both configured channels are forced inactive. Solenoid phase, remaining time, cycle number, and inspection inference count are available in `/stats` and shown in the web header.

The expander detected on this Jetson is an MCP23017-compatible device on `/dev/i2c-7` at address `0x20`. Set the driver board's verified electrical polarity before enabling it:

```text
CAPSULE_SOLENOID_ENABLED=false
CAPSULE_SOLENOID_CHIP=mcp23017
CAPSULE_SOLENOID_I2C_BUS=7
CAPSULE_SOLENOID_I2C_ADDRESS=0x20
CAPSULE_SOLENOID_ACTIVE_HIGH=true
CAPSULE_SOLENOID_INTAKE_CHANNEL=0
CAPSULE_SOLENOID_DISCHARGE_CHANNEL=1
CAPSULE_SOLENOID_INTAKE_SECONDS=2
CAPSULE_SOLENOID_INSPECTION_SECONDS=30
CAPSULE_SOLENOID_DISCHARGE_SECONDS=3
CAPSULE_SOLENOID_COOLDOWN_SECONDS=120
```

Keep `CAPSULE_SOLENOID_ENABLED=false` until `CAPSULE_SOLENOID_ACTIVE_HIGH` is known. Choosing the wrong polarity can energize a valve while the application considers it off.

For a supervised port-by-port hardware test of the Adafruit 8-channel board,
stop the web application so it does not share the expander, disconnect the
solenoid power supply for the first LED-only check, and run:

```bash
sudo .venv/bin/python scripts/test_solenoid_ports.py --energize
```

The test pulses outputs `0/A0` through `7/A7` one at a time for 0.2 seconds,
with every output off for 0.5 seconds between pulses, and repeats until Ctrl+C.
It defaults to `/dev/i2c-7` and address `0x20`, commands all eight outputs off on
startup and exit, and does not modify the MCP23017 B port. To test selected
outputs or make a fixed number of passes:

```bash
sudo .venv/bin/python scripts/test_solenoid_ports.py --energize --ports 0,3,7 --cycles 2
```

Use `--help` for timing, bus, address, and polarity options. On the Jetson
40-pin header, the complete logic wiring is 3.3 V (physical pin 1) to Vcc,
I2C1_SDA (pin 3) to SDA, I2C1_SCL (pin 5) to SCL, and GND (pin 9) to GND. Solenoid
power is separate: connect a correctly rated supply to the board's V+ and GND
terminal. Do not power a solenoid from the Jetson header.

The default trained OBB model is tracked through Git LFS at `models/trained/capsule_yolo11s_obb_best.pt`. Run `git lfs pull` after cloning to retrieve the model and labeled images, or set `CAPSULE_MODEL` to another model path mounted inside the container.

## OCEANMES connection

The edge-side OCEANMES client is isolated in `src/oceanmes/`; it does not
import the camera or ML stack and is disabled by default. Provision an edge
device in OCEANMES, copy the one-time bearer key into the untracked
`.env.jetson`, enable the integration, and verify configuration retrieval:

~~~bash
python -m src.oceanmes config
~~~

See [docs/oceanmes_connection.md](docs/oceanmes_connection.md) for the
connection boundary, environment variables, TLS policy, server contract, and
planned durable-outbox handoff.
