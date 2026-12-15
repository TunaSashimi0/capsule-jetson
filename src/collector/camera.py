from __future__ import annotations

import cv2

from src.capsule_yolo.gst_capture import GstPipeCapture
from src.capsule_yolo.video_source import (
    cv2_has_gstreamer, open_video_capture, parse_video_source,
)


def open_camera(source: str, *, tnr_mode=0, ee_mode=2, **options):
    spec = parse_video_source(source, **options)
    if spec.sensor_id is not None:
        pipeline = spec.capture_source.replace("nvarguscamerasrc ",
            f"nvarguscamerasrc tnr-mode={tnr_mode} ee-mode={ee_mode} ", 1)
        if options["exposure_us"] == 0:
            # In auto mode analog_gain is a ceiling, keeping noise bounded.
            gain = options["analog_gain"]
            pipeline = pipeline.replace(f'gainrange="{gain:g} {gain:g}"', f'gainrange="1 {gain:g}"')
            pipeline = pipeline.replace("nvarguscamerasrc ",
                f'nvarguscamerasrc exposuretimerange="100000 {int(1e9 / options["framerate"])}" ', 1)
        if not cv2_has_gstreamer():
            return GstPipeCapture(pipeline, options["width"], options["height"]), spec
        return cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER), spec
    return open_video_capture(source, **options)
