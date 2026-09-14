"""Deterministic inspection processing; sensor originals stay intact."""
from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImagingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    exposure_us: int = Field(default=17000, ge=0, le=47000)
    analog_gain: float = Field(default=1, ge=1, le=8)
    digital_gain: float = Field(default=1, ge=1, le=4)
    tnr_mode: int = Field(default=0, ge=0, le=2)
    ee_mode: int = Field(default=2, ge=0, le=2)
    focus_position: int | None = Field(default=None, ge=0, le=1023)
    focus_bus: int | None = Field(default=None, ge=0, le=255)
    roi_x: float = Field(default=0.25, ge=0, le=0.9)
    roi_y: float = Field(default=0.25, ge=0, le=0.9)
    roi_size: float = Field(default=0.5, ge=0.1, le=1)
    gamma: float = Field(default=1, ge=0.5, le=2.5)
    clahe: float = Field(default=0, ge=0, le=4)
    save_enhanced: bool = False

    @model_validator(mode="after")
    def roi_inside_frame(self):
        if self.roi_x + self.roi_size > 1.000001 or self.roi_y + self.roi_size > 1.000001:
            raise ValueError("Focus region must fit inside the image.")
        return self


def crop_roi(frame, settings):
    h, w = frame.shape[:2]
    x, y = int(settings.roi_x * w), int(settings.roi_y * h)
    return frame[y:min(h, y + max(1, int(settings.roi_size * h))),
                 x:min(w, x + max(1, int(settings.roi_size * w)))]


def focus_score(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Suppress single-pixel sensor noise before evaluating spatial detail.
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def metrics(frame, settings):
    roi = crop_roi(frame, settings)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return dict(mean_luma=round(float(gray.mean()), 1),
                shadow_pct=round(float(np.mean(gray <= 10) * 100), 2),
                highlight_pct=round(float(np.mean(np.max(roi, axis=2) >= 250) * 100), 2),
                sharpness=round(focus_score(roi), 2))


def enhance(frame, settings):
    result = frame
    if settings.gamma != 1:
        lut = np.round(255 * (np.arange(256) / 255) ** (1 / settings.gamma)).astype(np.uint8)
        result = cv2.LUT(result, lut)
    if settings.clahe > 0:
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=settings.clahe, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return result
