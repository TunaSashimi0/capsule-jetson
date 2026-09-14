# Camera verification and surface-detail tuning

Device check: 2026-09-14, Jetson Orin Nano, dual IMX219, 3280 × 2464 at a
requested 21 fps. The visible scene was the empty inspection chamber. These
checks establish source mapping, exposure response and focus on the chamber;
they do **not** establish defect-detection accuracy on capsules.

## Verified sources

| Collector view | Argus source | Focus actuator | Current V4L2 node |
| --- | --- | --- | --- |
| Camera 1 | `csi:0` | I²C bus 10 | `/dev/video1`, IMX219 10-0010 |
| Camera 2 | `csi:1` | I²C bus 9 | `/dev/video0`, IMX219 9-0010 |

The actuator mapping was measured by moving bus 9 and bus 10 independently
through positions 200, 500 and 800 and observing sharpness in both streams.
Bus 9 changed camera 2; bus 10 changed camera 1. V4L2 numbering differs from
Argus source numbering on this boot.

## Exposure findings

The original collector fixed exposure to 8 ms and both gains to 1×. It did not
apply a separate software darkening filter. `gst-inspect-1.0 nvarguscamerasrc`
also showed default fast temporal noise reduction and edge enhancement in the
ISP. The initial chamber checks disabled both controls. Following inspection
of reflective capsules, the collector now defaults to **High quality** ISP edge
enhancement (mode 2), with temporal noise reduction off. NVIDIA documents these
[camera properties](https://docs.nvidia.com/jetson/archives/r36.3/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html?highlight=nvcompositor).

Sequential measurements before the corrected focus scan, using the central
50% region and ISP noise reduction/edge enhancement disabled:

| Exposure | Analog gain | Camera 1 mean luma | Camera 2 mean luma |
| --- | --- | --- | --- |
| 8 ms | 1× | 70.2 | 69.9 |
| 20 ms | 1× | 106.9 | 106.7 |
| 40 ms | 1× | 147.4 | 147.2 |
| Automatic | up to 4× | 151.7 | 158.2 |

Luma is on a 0–255 scale. All four measurements had 0% pixels with a color
channel at or above 250 in that central region. These are application image
measurements, not calibrated lux or sensor exposure telemetry. Automatic mode
does not expose its selected shutter/gain through this collector.

The current saved settings and fresh-start defaults use **17 ms, analog 1×,
digital 1×, high-quality ISP edge enhancement**, gamma 1 and CLAHE off. The user
found 40 ms overly bright on the slightly reflective capsule surfaces and
selected 17 ms with high-quality edge enhancement on camera 1; that combination
was applied to both cameras. The table above records the earlier empty-chamber
measurements, not capsule exposure targets. With motion, reduce exposure and
increase physical illumination; tune against the smallest required defect
rather than simply maximizing brightness.

## Focus correction

The native GStreamer fallback could accumulate old frames upstream of its pipe.
The focus scan could consequently score an earlier lens position. The collector
now uses a one-buffer leaky queue, continuously drains the pipe into a latest-frame
slot, and allows 0.5 seconds for a lens movement to settle before measuring.
The autofocus score uses a lightly blurred grayscale Laplacian within the
selected region to reduce the influence of single-pixel noise.

After this correction, whole-frame scans selected positions **270** on bus 10
and **230** on bus 9. Scan final-to-worst sharpness ratios were approximately
**12.0×** and **7.2×**. Live images visibly resolve the chamber's surface texture,
screw threads and frame edges. The tuned pair is saved under
`data/captures/optics-check/`, with focus settings and image measurements in its
`metadata.json`.

A focus ratio below 1.2 triggers a low-detail warning. This is a heuristic,
not a calibrated confidence probability. Noise, lighting, subject movement and
region choice all affect sharpness scores. Move the focus region onto a real
capsule at its operating height before validating surface defects; the chamber
background may be at a different focal distance.

## Inspection and processing workflow

1. Position a known defective capsule at the normal inspection height. Select
   a 25% or 50% region around its surface in each preview and refocus.
2. Inspect the **Full-resolution original** and **Focus region** views. Ensure
   the smallest relevant defect is visible and highlights do not obscure it.
3. Adjust exposure and physical light placement first. Compare lighting angles
   on the same defect: low-angle/darkfield illumination can reveal scratches,
   while diffuse illumination can help with specular curved surfaces. See
   [darkfield lighting](https://www.edmundoptics.com/knowledge-center/application-notes/illumination/darkfield-illumination-with-ring-lights-for-machine-vision/)
   and [diffuse dome lighting](https://www.edmundoptics.com/knowledge-center/application-notes/illumination/brightfield-illumination-with-dome-lights-for-machine-vision/).
4. Compare modest gamma brightening and CLAHE against the original. CLAHE is
   local histogram equalization with a contrast limit; it can also emphasize
   noise, so visible contrast alone does not prove better defect detection.
   See [OpenCV's explanation](https://docs.opencv.org/3.4.0/d2/d74/tutorial_js_histogram_equalization.html).
5. Save enhanced copies only when useful. Originals always remain, and metadata
   records settings. Keep originals and their derivatives in the same dataset
   split. If processing helps model accuracy, apply the same deterministic
   processing to training and production inference.

No synthetic detail generation or learned restoration is used. The current
software processing is gamma and luminance-channel CLAHE. ISP noise reduction
and edge enhancement can be compared independently. Nothing here measures
capsule defects or replaces validation on labeled good/defective capsules.
