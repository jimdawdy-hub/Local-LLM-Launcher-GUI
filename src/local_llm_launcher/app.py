"""FastAPI application: API routes + the built frontend."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from importlib import resources
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import api
from .timing import router as timing_router


def create_app(extra_allowed_hosts: Iterable[str] = (), *, on_exit: Callable[[], None] | None = None) -> FastAPI:
    app = FastAPI(title="Local-LLM-Launcher-GUI")
    # DNS-rebinding protection: only loopback hosts may reach the API, plus
    # exact names the operator opts into (e.g. a `tailscale serve` address).
    extra = [host.strip().lower() for host in extra_allowed_hosts]
    if any(not host or "*" in host for host in extra):
        raise ValueError("allowed hosts must be exact names; wildcards are refused")
    app.include_router(api.router)
    app.include_router(timing_router)

    pending_changes = 0
    exiting = False

    @app.middleware("http")
    async def guard_changes(request: Request, call_next):
        nonlocal pending_changes
        if request.method in ("GET", "HEAD", "OPTIONS") or request.url.path == "/api/exit":
            return await call_next(request)
        origin = request.headers.get("origin")
        host = request.headers.get("host")
        if (request.headers.get("sec-fetch-site") in ("cross-site", "same-site")
                or (origin is not None and origin not in (f"http://{host}", f"https://{host}"))):
            return JSONResponse({"detail": "Open the launcher directly to make changes."}, status_code=403)
        if exiting:
            return JSONResponse({"detail": "The launcher is exiting."}, status_code=409)
        pending_changes += 1
        try:
            return await call_next(request)
        finally:
            pending_changes -= 1

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", *extra])

    @app.post("/api/exit")
    async def exit_launcher(request: Request, background: BackgroundTasks):
        nonlocal exiting
        api.require_direct_local(request, action="exit the launcher")
        if (request.url.hostname not in ("127.0.0.1", "localhost")
                or request.headers.get("origin") != str(request.base_url).rstrip("/")
                or request.headers.get("x-launcher-intent") != "exit"):
            raise HTTPException(403, "Open the launcher directly on this computer to exit.")
        if on_exit is None:
            raise HTTPException(503, "Use the launcher command to enable shutdown from the browser.")
        if exiting:
            return {"exiting": True}
        if (pending_changes or any(s["running"] for s in api.servers.list())
                or api.openwebui.status()["running"]
                or any(d["status"] == "running" for d in api.downloads.list())
                or api.benchmark_job.status["state"] in ("running", "stopping")
                or api.updates.status()["state"] == "running"):
            raise HTTPException(409, "Stop launcher-managed servers and Open WebUI, and let downloads, builds or benchmarks finish before exiting.")
        exiting = True
        background.add_task(on_exit)
        return {"exiting": True}

    static_dir = Path(str(resources.files("local_llm_launcher") / "static"))
    index = static_dir / "index.html"

    if (static_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon():
        return FileResponse(static_dir / "favicon.svg", media_type="image/svg+xml")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        if index.is_file():
            return FileResponse(index)
        return JSONResponse(
            {"error": "Frontend not built. Run: cd frontend && npm install && npm run build"},
            status_code=503,
        )

    return app
