"""Tests for the 2026-12-09 ComfyUI image-generation speedup enhancements:
1. Built-in EasyCache node injection (light / balanced / fast / off, + TorchCompileModel chaining)
2. ComfyUI --fast launch flags and global comfy_perf settings (with apply_all & low-step guard)
3. Multi-image batch generation (batch_size=2/4) in build_t2i and imagegen.run()
4. Reusable WebSocket completion buffering & pipelined queue_prompt / wait_prompt + cancel cleanup
5. /api/comfy/perf GET/PUT endpoints
"""
from __future__ import annotations

import json
import struct
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LORASTUDIO_DATA", str(tmp_path / "data"))
    for m in [m for m in sys.modules if m.startswith("lorastudio")]:
        del sys.modules[m]
    from lorastudio import config, evaluate, imagegen, models
    config._settings = None
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    hdr = json.dumps({
        "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]},
        "model.diffusion_model.input_blocks.0.0.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]},
    }).encode()
    ck = tmp_path / "models" / "checkpoints" / "sdxl_test.safetensors"
    ck.parent.mkdir(parents=True)
    ck.write_bytes(struct.pack("<Q", len(hdr)) + hdr)
    model = models.registry.add("SDXL Test", "illustrious", {"ckpt": str(ck)})
    return {"config": config, "evaluate": evaluate, "imagegen": imagegen, "model": model, "tmp": tmp_path}


def test_easycache_and_batch_size_in_graph(env):
    ev = env["evaluate"]
    sdxl = {"family": "sdxl", "variant": "illustrious", "files": {}}
    s = {"steps": 24, "cfg": 6.0, "sampler": "euler_ancestral", "scheduler": "normal", "easycache": "balanced", "compile": "on"}
    g = ev.build_t2i(sdxl, {"ckpt": "m.safetensors"}, [], "1girl", "lowres", 123, 1024, 1024, s, "pref", batch_size=4)
    assert g["5"]["inputs"]["batch_size"] == 4
    assert g["5ec"]["class_type"] == "EasyCache"
    assert g["5ec"]["inputs"]["reuse_threshold"] == pytest.approx(0.20)
    assert g["5tc"]["class_type"] == "TorchCompileModel"
    assert g["5tc"]["inputs"]["model"] == ["5ec", 0]
    assert g["6"]["inputs"]["model"] == ["5tc", 0]

    # Explicit "off" omits EasyCache
    g_off = ev.build_t2i(sdxl, {"ckpt": "m.safetensors"}, [], "1girl", "", 1, 1024, 1024, {**s, "easycache": "off", "compile": "off"}, "p")
    assert "5ec" not in g_off and "5tc" not in g_off

    # H3-Image also wires EasyCache cleanly
    h3 = {"family": "h3_image", "variant": "h3_image", "files": {}}
    g_h3 = ev.build_t2i(h3, {"dit": "d", "te": "t", "vae": "v"}, [], "a cat", "", 7, 1024, 1024,
                        {"steps": 20, "cfg": 3.5, "sampler": "euler", "scheduler": "simple", "easycache": "light"}, "p")
    assert g_h3["5ec"]["class_type"] == "EasyCache"
    assert g_h3["5ec"]["inputs"]["reuse_threshold"] == pytest.approx(0.12)
    assert g_h3["6"]["inputs"]["model"] == ["5ec", 0]


def test_fast_flag_and_global_comfy_perf_propagation(env):
    ev = env["evaluate"]
    assert ev._fast_flag("") == []
    assert ev._fast_flag("fp8") == ["--fast", "fp8_matrix_mult", "cublas_ops"]
    assert ev._fast_flag("all") == ["--fast"]

    saved = ev.set_comfy_perf({"fast_mode": "fp8", "easycache": "balanced", "apply_all": True})
    assert saved["fast_mode"] == "fp8" and saved["easycache"] == "balanced" and saved["apply_all"] is True

    # Applies to eval and generate when apply_all=True
    assert ev.effective_perf("eval")["fast_mode"] == "fp8"
    assert ev.effective_perf("generate")["easycache"] == "balanced"

    # High-step schedule gets EasyCache; low-step (<10) fast schedule skips automatic EasyCache
    s_hi = ev.apply_perf_sampling({"steps": 24, "cfg": 6.0}, for_job="eval")
    s_lo = ev.apply_perf_sampling({"steps": 6, "cfg": 1.0}, for_job="eval")
    s_explicit_off = ev.apply_perf_sampling({"steps": 24, "easycache": "off"}, for_job="imagegen")
    assert s_hi.get("easycache") == "balanced"
    assert "easycache" not in s_lo
    assert s_explicit_off.get("easycache") == "off"

    # apply_all=False isolates eval and generate while keeping imagegen accelerated
    ev.set_comfy_perf({"apply_all": False})
    assert ev.effective_perf("imagegen")["fast_mode"] == "fp8"
    assert ev.effective_perf("eval")["fast_mode"] == ""
    assert ev.effective_perf("generate")["easycache"] == ""


def test_imagegen_batch_generation_runs_in_chunks(env, monkeypatch):
    ig, ev, model, tmp = env["imagegen"], env["evaluate"], env["model"], env["tmp"]

    class Runner:
        def enqueue_task(self, owner, label, fn, on_cancel=None):
            return SimpleNamespace()

    form = {
        "model_id": model["id"], "positive": "1girl, smile", "negative": "lowres",
        "loras": [], "width": 832, "height": 1216, "count": 5, "batch_size": 2,
        "seed": 100, "sampling": {"steps": 20, "easycache": "light"},
    }
    entry = ig.submit(form, Runner())
    assert entry["settings"]["batch_size"] == 2
    # Invalid batch size falls back cleanly to 1 (omitted from settings)
    bad = ig.submit({**form, "batch_size": 99}, Runner())
    assert "batch_size" not in bad["settings"]

    out_root = env["config"].DATA_DIR / "comfy_output"
    out_root.mkdir(parents=True, exist_ok=True)
    seen_batches: list[int] = []
    seen_ec: list[str] = []

    monkeypatch.setattr(ev.comfy, "ensure_started", lambda *a, **kw: None)
    monkeypatch.setattr(ev.comfy, "log_size", lambda: 0)
    monkeypatch.setattr(ev.comfy, "running", lambda: False)
    monkeypatch.setattr(ig, "_arm_idle_stop", lambda: None)

    def fake_run_prompt(g, timeout=900, on_progress=None):
        bs = g["5"]["inputs"]["batch_size"]
        seen_batches.append(bs)
        seen_ec.append(g.get("5ec", {}).get("class_type", ""))
        files = []
        for k in range(bs):
            fn = f"out_{len(seen_batches)}_{k}.png"
            (out_root / fn).write_bytes(b"\x89PNG\r\n\x1a\n")
            files.append({"filename": fn, "subfolder": "", "type": "output"})
        return files

    monkeypatch.setattr(ev.comfy, "run_prompt", fake_run_prompt)
    ig.run(entry["id"])

    done = ig.get_entry(entry["id"])
    assert done["status"] == "done"
    assert seen_batches == [2, 2, 1]
    assert seen_ec == ["EasyCache", "EasyCache", "EasyCache"]
    assert len(done["images"]) == 5


def test_pipeline_prefetch_and_cancel_cleanup(env, monkeypatch):
    ig, ev, model = env["imagegen"], env["evaluate"], env["model"]

    class Runner:
        def enqueue_task(self, owner, label, fn, on_cancel=None):
            return SimpleNamespace()

    entry = ig.submit({
        "model_id": model["id"], "positive": "1girl", "negative": "",
        "loras": [], "width": 512, "height": 512, "count": 3, "seed": 10, "sampling": {},
    }, Runner())

    out_root = env["config"].DATA_DIR / "comfy_output"
    out_root.mkdir(parents=True, exist_ok=True)
    events: list[tuple[str, str]] = []
    pid_seq = iter(["P1", "P2", "P3"])

    monkeypatch.setattr(ev.comfy, "ensure_started", lambda *a, **kw: None)
    monkeypatch.setattr(ev.comfy, "log_size", lambda: 0)
    monkeypatch.setattr(ev.comfy, "running", lambda: True)
    monkeypatch.setattr(ev.comfy, "_acquire_ws", lambda cb: (None, "cli"))
    monkeypatch.setattr(ig, "_arm_idle_stop", lambda: None)

    def fake_queue(g, client_id=None):
        pid = next(pid_seq)
        events.append(("queue", pid))
        return pid

    def fake_wait(pid, timeout=900, on_progress=None, cancels=None, sock=None):
        events.append(("wait", pid))
        fn = f"{pid}.png"
        (out_root / fn).write_bytes(b"\x89PNG\r\n\x1a\n")
        return [{"filename": fn, "subfolder": "", "type": "output"}]

    monkeypatch.setattr(ev.comfy, "queue_prompt", fake_queue)
    monkeypatch.setattr(ev.comfy, "wait_prompt", fake_wait)
    monkeypatch.setattr(ev.comfy, "_wait_prompt", lambda pid, timeout, sock, cancels=None: fake_wait(pid))
    ig.run(entry["id"])

    assert ig.get_entry(entry["id"])["status"] == "done"
    # P2 is queued right after P1 completes (before waiting for P2), P3 right after P2 completes
    assert events == [("queue", "P1"), ("wait", "P1"), ("queue", "P2"), ("wait", "P2"), ("queue", "P3"), ("wait", "P3")]


def test_progress_socket_reuses_and_buffers_early_completion(env):
    ev = env["evaluate"]
    # Build a _ProgressSocket instance without opening a real TCP socket
    sock = object.__new__(ev._ProgressSocket)
    sock.prompt_id = None
    sock.last = 0.0
    sock.done = threading.Event()
    sock._cb = None
    sock._done_pids = {"EARLY_PID"}
    sock._closed = False
    sock._alive = True

    sock.prepare(lambda s, m: None)
    sock.bind("EARLY_PID")
    assert sock.done.is_set()
    sock.detach()
    assert sock.prompt_id is None and not sock.done.is_set()


def test_comfy_perf_api_routes(env):
    from fastapi.testclient import TestClient
    from lorastudio import server

    client = TestClient(server.app)
    r = client.get("/api/comfy/perf")
    assert r.status_code == 200
    assert r.json()["perf"]["fast_mode"] == ""

    r2 = client.put("/api/comfy/perf", json={"fast_mode": "fp8", "easycache": "light", "apply_all": False})
    assert r2.status_code == 200
    assert r2.json()["perf"] == {
        "attention": "", "fast_mode": "fp8", "easycache": "light", "compile": "", "apply_all": False,
    }

    r3 = client.put("/api/comfy/perf", json={"fast_mode": "invalid"})
    assert r3.status_code == 400
