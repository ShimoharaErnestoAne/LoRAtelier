"""Regression tests for the 2026-12-09 audit fixes:
1. 16-bit greyscale images survive training prep/export, masks.on_white, and JPEG export without clipping to white.
2. Concurrent Job.progress mutations + progress_copy() serialization never race.
3. ai-toolkit optimizer.pt updates in _register_checkpoints reject truncated (in-progress) files.
4. Async event bus subscription delivers events published from worker threads.
5. Windows PDH shared_gpu_memory_gb reads without spawning PowerShell.
"""
from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lorastudio import events, gpu, masks, server, training  # noqa: E402
from lorastudio.store import Project  # noqa: E402


def _make_16bit_png(path: Path) -> Path:
    # Mid-grey 16-bit image (~50% brightness): Pillow's plain .convert("RGB") clips values >255 to 255 (pure white).
    arr = np.full((64, 64), 32768, dtype=np.uint16)
    arr[:32, :] = 16384
    Image.fromarray(arr).save(path, "PNG")
    return path


def test_16bit_greyscale_not_clipped_in_training_and_previews(tmp_path):
    src = _make_16bit_png(tmp_path / "scan16.png")
    assert training.needs_prep(src)

    out = tmp_path / "exported.png"
    training._export_image(src, out, crop=None, prep=True)
    with Image.open(out) as im:
        a = np.asarray(im.convert("RGB"))
    # Top half ~64, bottom half ~127 — must NOT be clipped to 255
    assert 50 <= int(a[:32].mean()) <= 75
    assert 115 <= int(a[32:].mean()) <= 140

    jpg_bytes = server._clean_jpeg(src)
    with Image.open(io.BytesIO(jpg_bytes)) as im:
        ja = np.asarray(im.convert("RGB"))
    assert 50 <= int(ja[:32].mean()) <= 75
    assert 115 <= int(ja[32:].mean()) <= 140


def test_job_progress_concurrent_copy_and_mutation():
    job = training.Job(None, 1)
    job.vram_ctx = ("sdxl", {"train_batch_size": 2, "resolution": 1024})
    stop = threading.Event()
    errors: list[Exception] = []

    def mutator():
        try:
            for i in range(400):
                with job.lock:
                    job.progress["step"] = i
                    job.progress["spill_gb"] = 2.0 if i % 2 else None
                    if i % 2:
                        job.progress.pop("spill_gb", None)
                    training.update_vram_warning(job)
        except Exception as e:
            errors.append(e)
        finally:
            stop.set()

    t = threading.Thread(target=mutator)
    t.start()
    try:
        while not stop.is_set():
            json.dumps(job.progress_copy(), ensure_ascii=False)
    finally:
        t.join()
    assert not errors


def test_aitk_optimizer_update_requires_complete_zip(tmp_path):
    p = Project(tmp_path / "proj")
    try:
        with p.tx() as db:
            rid = db.execute(
                "INSERT INTO runs(created, status, name, config, run_dir) VALUES(?,?,?,?,?)",
                (time.time(), "training", "r1", json.dumps({"output_name": "m", "engine": training.AITK}), str(tmp_path / "run")),
            ).lastrowid
        out_dir = tmp_path / "run" / "output" / "m"
        out_dir.mkdir(parents=True)

        def write_valid_safetensors(f: Path):
            hdr = json.dumps({"w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
            f.write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\x00\x00")

        def write_valid_zip(f: Path):
            with zipfile.ZipFile(f, "w") as zf:
                zf.writestr("data.pkl", b"ok")

        s1 = out_dir / "m_000000100.safetensors"
        write_valid_safetensors(s1)
        opt = out_dir / "optimizer.pt"
        write_valid_zip(opt)

        runner = training.Runner.__new__(training.Runner)
        job = training.Job(p, rid)
        job.output_name = "m"
        runner._register_checkpoints(job, out_dir, final=True)
        states = [c for c in p.checkpoints(rid) if c["kind"] == "state"]
        assert len(states) == 1 and states[0]["step"] == 100

        # Second save: LoRA written, optimizer.pt truncated mid-overwrite -> step must stay 100
        s2 = out_dir / "m_000000200.safetensors"
        write_valid_safetensors(s2)
        opt.write_bytes(b"PK\x03\x04truncated")
        runner._register_checkpoints(job, out_dir, final=True)
        states = [c for c in p.checkpoints(rid) if c["kind"] == "state"]
        assert len(states) == 1 and states[0]["step"] == 100

        # Once optimizer.pt finishes writing a valid zip -> step advances to 200
        write_valid_zip(opt)
        runner._register_checkpoints(job, out_dir, final=True)
        states = [c for c in p.checkpoints(rid) if c["kind"] == "state"]
        assert len(states) == 1 and states[0]["step"] == 200
    finally:
        p.close()


def test_bus_subscribe_async():
    async def run():
        b = events.Bus()
        q = b.subscribe_async(asyncio.get_running_loop())
        assert b.listeners() == 1
        t = threading.Thread(target=lambda: b.publish("ping", n=42))
        t.start()
        t.join()
        raw = await asyncio.wait_for(q.get(), timeout=2.0)
        assert json.loads(raw) == {"type": "ping", "n": 42}
        b.unsubscribe_async(q)
        assert b.listeners() == 0

    asyncio.run(run())


def test_shared_gpu_memory_pdh_no_powershell(monkeypatch):
    def forbid_run(*a, **kw):
        raise AssertionError("PowerShell should not be spawned when Windows PDH succeeds")

    if sys.platform == "win32":
        monkeypatch.setattr(gpu.subprocess, "run", forbid_run)
        val = gpu.shared_gpu_memory_gb()
        assert val is None or val >= 0.0
