"""Scale controls shared by the inference UI and supervised test launcher."""
from __future__ import annotations

from typing import Callable

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.capsule_yolo.weighing import DemoScale, WeighingService


class CalibrationMass(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    known_grams: float = Field(gt=0)


class DemoMass(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    grams: float = Field(ge=-10000, le=10000)


def scale_router(service: WeighingService, *, snapshot: Callable[[], dict],
                 manual_controls_available: Callable[[], bool],
                 demo_scale: DemoScale | None = None,
                 on_empty_tare: Callable[[], None] | None = None) -> APIRouter:
    router = APIRouter(prefix="/weighing")

    def check_manual() -> None:
        if not service.settings.enabled:
            raise HTTPException(409, "Weighing is disabled; start the supervised weighing test launcher")
        if not manual_controls_available():
            raise HTTPException(409, "Stop the automatic valve cycle before using manual scale controls")

    def perform(action: Callable):
        check_manual()
        try:
            result = action()
            return {"ok": True, "result": result, "weighing": service.stats()}
        except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/stats")
    def stats() -> dict:
        return {**service.stats(), "manual_controls_available": manual_controls_available()}

    @router.post("/tare")
    def tare() -> dict:
        def zero():
            # When cameras are running they must agree the chamber is empty.
            current = snapshot()
            service.tare(empty_snapshot=snapshot if current.get("status") == "running" else None)
            if on_empty_tare is not None:
                on_empty_tare()
        return perform(zero)

    @router.post("/calibrate")
    def calibrate(payload: CalibrationMass) -> dict:
        return perform(lambda: service.calibrate(payload.known_grams))

    @router.post("/check-reference")
    def check_reference() -> dict:
        return perform(service.check_reference)

    @router.post("/record")
    def record() -> dict:
        return perform(lambda: service.record(snapshot))

    if demo_scale is not None:
        @router.post("/demo-load")
        def demo_load(payload: DemoMass) -> dict:
            check_manual()
            demo_scale.grams = payload.grams
            return {"ok": True}

    return router
