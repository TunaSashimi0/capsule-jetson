from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.collector.service import CollectionError, Collector

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"


class CaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class BatchRequest(CaptureRequest):
    interval: float = Field(default=2, ge=0.5, le=3600, allow_inf_nan=False)
    limit: int = Field(default=100, ge=0, le=100000)


def create_app(collector: Collector) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        collector.start()
        try:
            yield
        finally:
            collector.close()

    app = FastAPI(title="Training image collector", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        # Browser mutations must come from this interface (also works over SSH).
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and origin != str(request.base_url).rstrip("/"):
                return JSONResponse({"detail": "Cross-origin requests are not allowed."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(CollectionError)
    async def collection_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(OSError)
    async def storage_error(request, exc):
        return JSONResponse({"detail": f"Capture/storage error: {exc}"}, status_code=503)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status():
        return collector.status()

    @app.get("/api/preview/{index}")
    def preview(index: int):
        if index not in (0, 1):
            raise HTTPException(404, "Unknown camera")
        jpeg = collector.preview(index)
        if not jpeg:
            return Response(status_code=204)
        return Response(jpeg, media_type="image/jpeg")

    @app.post("/api/capture")
    def capture(payload: CaptureRequest):
        return collector.capture(payload.session)

    @app.post("/api/camera/{index}/settings")
    def camera_settings(index: int, payload: dict, refocus: bool = False):
        if index not in (0, 1):
            raise HTTPException(404, "Unknown camera")
        try:
            return collector.configure(index, payload, refocus=refocus)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/camera/{index}/focus")
    def refocus(index: int):
        if index not in (0, 1):
            raise HTTPException(404, "Unknown camera")
        return collector.configure(index, {}, refocus=True)

    @app.get("/api/inspection/{index}")
    def inspection(index: int, processed: bool = False, roi: bool = False):
        if index not in (0, 1):
            raise HTTPException(404, "Unknown camera")
        return Response(collector.inspection(index, processed=processed, roi=roi), media_type="image/jpeg")

    @app.post("/api/batch/start")
    def start_batch(payload: BatchRequest):
        collector.start_batch(payload.session, payload.interval, payload.limit)
        return collector.status()

    @app.post("/api/batch/stop")
    def stop_batch():
        collector.stop_batch()
        return collector.status()

    return app


def main():
    parser = argparse.ArgumentParser(description="Collect paired training images on the Jetson.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--source", default="csi:0")
    parser.add_argument("--secondary-source", default="csi:1")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--width", type=int, default=3280)
    parser.add_argument("--height", type=int, default=2464)
    parser.add_argument("--fps", type=int, default=21)
    parser.add_argument("--no-autofocus", action="store_true")
    parser.add_argument("--demo", action="store_true", help="Synthetic frames; saves to data/capture-demo by default")
    args = parser.parse_args()
    if not (320 <= args.width <= 8192 and 240 <= args.height <= 8192 and 1 <= args.fps <= 120):
        parser.error("Use width 320–8192, height 240–8192 and fps 1–120.")
    if args.source == args.secondary_source and not args.demo:
        parser.error("Choose two different camera sources.")
    collector = Collector(args.output or ROOT / "data" / ("capture-demo" if args.demo else "captures"),
        (args.source, args.secondary_source), width=args.width, height=args.height,
        fps=args.fps, autofocus=not args.no_autofocus, demo=args.demo)
    import uvicorn
    uvicorn.run(create_app(collector), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
