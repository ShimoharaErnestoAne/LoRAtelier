"""Modular FastAPI routes split out of server.py:
- App log inspection & cleanup (/api/app_logs/*)
- Post-Hoc EMA merging of saved LoRA checkpoints (/api/projects/{pid}/runs/{rid}/ema*)
- ComfyUI acceleration packages: Triton + SageAttention (/api/comfy/speedup*)
- Material analysis tagger selection (/api/analysis/tagger)
"""
from __future__ import annotations

import time
from typing import Callable

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from . import addons, analysis, ema, evaluate, projectio


def build_router(get_project: Callable) -> APIRouter:
    router = APIRouter()

    # ---- app logs (split out from server.py)
    @router.get("/api/app_logs")
    def app_logs():
        return projectio.app_logs()

    @router.get("/api/app_logs/zip")
    def app_logs_zip():
        return Response(
            projectio.app_logs_zip(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="LoRAtelier_logs_{time.strftime("%Y%m%d-%H%M%S")}.zip"'},
        )

    @router.get("/api/app_logs/{name}")
    def app_log_tail(name: str, tail: int = 300):
        try:
            return projectio.app_log_tail(name, max(1, min(tail, 2000)))
        except ValueError:
            raise HTTPException(404, "そのログはありません")

    @router.post("/api/app_logs/clear")
    def app_logs_clear():
        return projectio.clear_app_logs()

    # ---- Post-Hoc EMA checkpoint merging
    @router.get("/api/projects/{pid}/runs/{rid}/ema/status")
    def ema_status(pid: str, rid: int):
        get_project(pid)
        return {"available": ema.available()}

    @router.post("/api/projects/{pid}/runs/{rid}/ema")
    def ema_merge(pid: str, rid: int, body: dict | None = None):
        p = get_project(pid)
        b = body or {}
        paths = b.get("paths") or None
        mode = b.get("mode", "sigma")
        try:
            if mode == "beta":
                sigma_rel, beta = None, float(b.get("beta", ema.DEFAULT_BETA))
            else:
                sigma_rel, beta = float(b.get("sigma_rel", ema.DEFAULT_SIGMA_REL)), ema.DEFAULT_BETA
            return ema.merge_run_checkpoints(p, rid, paths, sigma_rel=sigma_rel, beta=beta)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(500, str(e))

    # ---- ComfyUI acceleration (Triton + SageAttention)
    @router.get("/api/comfy/speedup")
    def comfy_speedup_get():
        return addons.speedup_state()

    @router.post("/api/comfy/speedup/install")
    def comfy_speedup_install(body: dict | None = None):
        b = body or {}
        try:
            return addons.start_comfy_speedup(include_sage=bool(b.get("include_sage", True)))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    # ---- Global ComfyUI performance settings (attention, --fast, EasyCache, torch.compile, apply_all)
    @router.get("/api/comfy/perf")
    def comfy_perf_get():
        return {"perf": evaluate.comfy_perf(), "installed": evaluate.attention_installed()}

    @router.put("/api/comfy/perf")
    def comfy_perf_set(body: dict | None = None):
        try:
            perf = evaluate.set_comfy_perf(body or {})
            return {"perf": perf, "installed": evaluate.attention_installed()}
        except ValueError as e:
            raise HTTPException(400, str(e))

    # ---- Material analysis tagger selection
    @router.get("/api/analysis/tagger")
    def analysis_tagger_get():
        return {"current": analysis.current_tagger(), "choices": analysis.ANALYSIS_TAGGERS}

    @router.put("/api/analysis/tagger")
    def analysis_tagger_set(body: dict):
        try:
            cur = analysis.set_tagger(str((body or {}).get("tagger") or ""))
            return {"current": cur, "choices": analysis.ANALYSIS_TAGGERS}
        except ValueError as e:
            raise HTTPException(400, str(e))

    return router
