import asyncio
import datetime
import logging
import os
import secrets
import time

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader

from .. import auth
from . import stream as video_stream
from .context import API_USER, CTX
from .repository import Conflict
from .schemas import AlertStatusIn, CameraIn, LoginIn

log = logging.getLogger("neurofusion.api")
STARTED = time.time()


def iso(ts):
    return None if ts is None else datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat()


def stamp(obj):
    """Adds ISO timestamps next to the stored epoch values."""
    if isinstance(obj, list):
        return [stamp(o) for o in obj]
    if isinstance(obj, dict):
        d = {k: stamp(v) for k, v in obj.items()}
        for k in ("ts", "timestamp", "last_seen", "created_ts", "last_run"):
            if isinstance(obj.get(k), (int, float)):
                d[k + "_iso"] = iso(obj[k])
        return d
    return obj


_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Value of NF_API_KEY")


def anonymous_allowed():
    """Unauthenticated API access is only possible when explicitly enabled (local development)."""
    return os.environ.get("NF_API_ALLOW_ANON", "").lower() in ("1", "true", "yes")


def key_ok(supplied):
    """True if the request may proceed. Fails CLOSED: with no NF_API_KEY the API refuses everything
    unless NF_API_ALLOW_ANON=true is set on purpose."""
    expected = os.environ.get("NF_API_KEY", "")
    if not expected:
        return anonymous_allowed()
    return secrets.compare_digest((supplied or "").encode(), expected.encode())


def bearer(header):
    return header[7:].strip() if (header or "").lower().startswith("bearer ") else ""


async def require_key(request: Request, x_api_key: str | None = Depends(_key_header)):
    API_USER.set(None)
    token = bearer(request.headers.get("authorization"))
    if token:
        user = auth.validate_session(token)
        if not user:
            raise HTTPException(401, "invalid or expired login token")
        API_USER.set(user["user_id"])
        return
    if not key_ok(x_api_key):
        if not os.environ.get("NF_API_KEY") and not anonymous_allowed():
            raise HTTPException(503, "API locked: set NF_API_KEY (or NF_API_ALLOW_ANON=true for local development only)")
        raise HTTPException(401, "invalid or missing X-API-Key")


def repo():
    if CTX.repo is None:
        CTX.open_store()
    return CTX.repo


router = APIRouter(prefix="/api", dependencies=[Depends(require_key)])


@router.get("/health")
def health():
    ok = repo().s.rows("SELECT 1 AS ok")[0]["ok"] == 1
    return {"status": "ok" if ok else "degraded", "database": ok, "live_pipeline_attached": CTX.live,
            "fusion_running": bool(CTX.runner and CTX.runner.is_running), "uptime_s": round(time.time() - STARTED, 1)}


@router.get("/cameras")
def cameras():
    return stamp(repo().cameras())


@router.post("/cameras", status_code=201)
def add_camera(body: CameraIn):
    return stamp(repo().add_camera(body.camera_id, body.name, body.type, body.url))


@router.delete("/cameras/{camera_id}", status_code=204)
def delete_camera(camera_id: str):
    repo().delete_camera(camera_id)


@router.get("/cameras/{camera_id}/status")
def camera_status(camera_id: str):
    cam = repo().camera(camera_id)
    live = None
    if CTX.manager is not None:
        st = CTX.manager.get_camera_status()
        live = {"state": str(getattr(st, "state", "")), "fps": getattr(st, "fps", None)}
    return stamp({**cam, "module1_live_status": live,
                  "note": "Module 1 serves one live camera at a time; status is the active camera's."})


@router.get("/detections")
def detections(camera_id: str | None = None, limit: int = Query(50, ge=1, le=500)):
    live = None
    if CTX.engine is not None and CTX.engine.latest():
        r = CTX.engine.latest()[1]
        live = {"camera_id": r.camera_id, "person_count": r.person_count, "inference_ms": r.inference_ms,
                "processing_fps": CTX.engine.fps, "timestamp": r.timestamp}
    return stamp({"live": live, "history": repo().detections(camera_id, limit)})


@router.get("/crowd/analysis")
def crowd(camera_id: str | None = None, limit: int = Query(100, ge=1, le=1000)):
    live = CTX.engine.analytics.latest.to_dict() if CTX.engine is not None and CTX.engine.analytics and CTX.engine.analytics.latest else None
    return stamp({"live": live, "history": repo().crowd(camera_id, limit)})


@router.get("/audio/events")
def audio_events(camera_id: str | None = None, limit: int = Query(50, ge=1, le=500)):
    return stamp({"note": "Audio events may include heuristic or optional model-based sound labels; labels are supporting evidence, not proof.",
                  "events": repo().audio_events(camera_id, limit)})


@router.get("/agents/status")
def agents():
    from ..agents import NeuroFusionSupervisor
    return stamp({"agents": [a.name for a in NeuroFusionSupervisor().agents],
                  "note": "Deterministic evidence-review agents (not LLM agents). See /api/agents/review.",
                  "components": repo().components()})


@router.get("/agents/review")
def agents_review(camera_id: str | None = None):
    """Runs the evidence-review workflow over the latest fusion result."""
    from ..agents import NeuroFusionSupervisor, evidence_from_fusion
    latest = fusion_latest(camera_id)
    return stamp(NeuroFusionSupervisor().run(evidence_from_fusion(latest)))


@router.get("/fusion/latest")
def fusion_latest(camera_id: str | None = None):
    if CTX.runner is not None and CTX.runner.latest and (camera_id in (None, CTX.runner.latest["camera_id"])):
        return stamp({"source": "live", **CTX.runner.latest})
    ev = repo().latest_fusion(camera_id)
    if ev is None:
        raise HTTPException(404, "no fusion results yet")
    return stamp({"source": "database", **ev})


@router.get("/alerts")
def alerts(status: str | None = None, level: str | None = None, limit: int = Query(50, ge=1, le=500)):
    return stamp(repo().alerts(status, level, limit))


@router.get("/alerts/{alert_id}")
def alert(alert_id: str):
    return stamp(repo().alert(alert_id))


@router.patch("/alerts/{alert_id}/status")
def alert_status(alert_id: str, body: AlertStatusIn):
    return stamp(repo().set_alert_status(alert_id, body.status))


@router.get("/events/history")
def history(camera_id: str | None = None, risk: str | None = None, since: float | None = None,
            until: float | None = None, limit: int = Query(100, ge=1, le=1000)):
    return stamp(repo().history(camera_id, risk, since, until, limit))


@router.get("/evidence/{event_id}")
def evidence(event_id: str):
    return stamp(repo().evidence(event_id))


def snapshot():
    r = repo()
    latest = CTX.runner.latest if CTX.runner is not None and CTX.runner.latest else r.latest_fusion()
    return stamp({"timestamp": time.time(), "live": CTX.live, "fusion": latest, "cameras": r.cameras(),
                  "open_alerts": len(r.alerts(status="open", limit=500))})


def create_app():
    app = FastAPI(title="NeuroFusion-AI API", version="2.0.0", description="NeuroFusion AI final release API; monitoring outputs require human review.")
    origins = [o.strip() for o in os.environ.get("NF_API_CORS_ORIGINS", "http://localhost:8501").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "PATCH", "DELETE"],
                       allow_headers=["Authorization", "X-API-Key", "Content-Type"])
    app.include_router(router)

    @app.post("/api/login")
    def login(body: LoginIn):
        """Returns a 12-hour token. Send it as 'Authorization: Bearer <token>' to reach your own data."""
        try:
            user = auth.authenticate(body.email, body.password)
        except auth.LockedOut as exc:
            raise HTTPException(429, str(exc)) from None
        if not user:
            raise HTTPException(401, "invalid email or password")
        return {"token": auth.create_session(user["user_id"], 12 * 3600), "email": user["email"]}

    @app.post("/api/logout", status_code=204)
    def logout(request: Request):
        auth.revoke_session(bearer(request.headers.get("authorization")))

    @app.get("/stream/{token}.mjpg")
    def live_video(token: str):
        """Live MJPEG video; the unguessable per-session token is the credential."""
        entry = video_stream.lookup(token)
        if entry is None:
            raise HTTPException(404, "unknown or expired stream")
        return StreamingResponse(video_stream.mjpeg(entry, should_stop=lambda: video_stream.lookup(token) is None), headers={"Cache-Control": "no-store"},
                                 media_type="multipart/x-mixed-replace; boundary=frame")

    @app.exception_handler(KeyError)
    async def _nf(request: Request, exc: KeyError):
        return JSONResponse(status_code=404, content={"detail": f"not found: {exc.args[0]}"})

    @app.exception_handler(Conflict)
    async def _conflict(request: Request, exc: Conflict):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def _bad(request: Request, exc: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.websocket("/ws/monitoring")
    async def monitoring(ws: WebSocket):
        supplied = ws.headers.get("x-api-key") or ws.query_params.get("api_key") or ""  # header preferred: URLs get logged
        token = bearer(ws.headers.get("authorization"))
        user = auth.validate_session(token) if token else None
        API_USER.set(user["user_id"] if user else None)
        if not (user or (not token and key_ok(supplied))):
            await ws.close(code=4401)
            return
        await ws.accept()
        try:
            while True:
                await ws.send_json(await asyncio.to_thread(snapshot))  # DB work off the event loop
                await asyncio.sleep(1.0)
        except (WebSocketDisconnect, RuntimeError):
            log.info("monitoring client disconnected")

    return app
