"""Tests for the 2026-12-09 improvements (Items 1-8):
1. Post-Hoc EMA merging (real musubi-tuner script when envs/train exists + checkpoint/eval integration).
2. Schedule-Free / Prodigy / Automagic optimizer presets, validation, warnings, and gradient_checkpointing_skip_blocks.
3. ComfyUI TorchCompileModel graph node and speedup status endpoint.
4. Analysis tagger selection & cache key isolation, plus staged VRAM release in analysis_worker.
5. Split FastAPI APIRouter routes (/api/app_logs, /api/comfy/speedup, /api/analysis/tagger, /api/projects/.../ema).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lorastudio import analysis, config, ema, evaluate, presets, server, training  # noqa: E402
from lorastudio.store import Project  # noqa: E402


def _write_dummy_lora(path: Path, val: float) -> None:
    """Minimal valid safetensors LoRA file with float32 weights and scalar alpha."""
    w = np.full((2, 2), val, dtype=np.float32).tobytes()
    a = np.array(4.0, dtype=np.float32).tobytes()
    hdr = json.dumps({
        "lora_unet_block0.lora_down.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, len(w)]},
        "lora_unet_block0.alpha": {"dtype": "F32", "shape": [], "data_offsets": [len(w), len(w) + len(a)]},
    }).encode("utf-8")
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr + w + a)


def test_post_hoc_ema_real_script_and_eval_integration(tmp_path):
    p = Project(tmp_path / "proj")
    try:
        run_dir = tmp_path / "run"
        out_dir = run_dir / "output"
        out_dir.mkdir(parents=True)
        snap = {"output_name": "char_test", "engine": "sd-scripts", "kind": "character", "trigger": "chr_a1",
                "model": {"family": "sdxl", "variant": "illustrious", "files": {"ckpt": "x.safetensors"}},
                "values": {"max_train_steps": 400}, "items": []}
        with p.tx() as db:
            rid = db.execute("INSERT INTO runs(created, status, name, config, run_dir) VALUES(?,?,?,?,?)",
                             (time.time(), "done", "r1", json.dumps(snap), str(run_dir))).lastrowid
        f1 = out_dir / "char_test-step200.safetensors"
        f2 = out_dir / "char_test-step400.safetensors"
        _write_dummy_lora(f1, 1.0)
        _write_dummy_lora(f2, 3.0)
        with p.tx() as db:
            db.execute("INSERT INTO checkpoints(run_id, step, path, kind, created) VALUES(?,?,?,?,?)",
                       (rid, 200, str(f1), "lora", time.time()))
            db.execute("INSERT INTO checkpoints(run_id, step, path, kind, created) VALUES(?,?,?,?,?)",
                       (rid, 400, str(f2), "lora", time.time()))

        if not ema.available():
            pytest.skip("envs/train or musubi-tuner lora_post_hoc_ema.py not installed")

        res = ema.merge_run_checkpoints(p, rid, [str(f2), str(f1)], sigma_rel=None, beta=0.5)
        assert res["step"] == -1
        assert res["label"] == "EMA 合成 #1"
        assert res["sources"] == [200, 400]   # sorted ascending despite reversed input
        merged = Path(res["path"])
        assert merged.is_file() and training.lora_file_complete(merged)

        # default_spec ignores negative-step EMA entries, while checkpoints list includes them
        spec = evaluate.default_spec(p, p.run(rid))
        assert -1 not in spec["checkpoints"]
        assert any(c["step"] == -1 for c in p.checkpoints(rid))

        # recommend handles negative-step EMA columns cleanly
        imgs = [{"ckpt": "base", "strength": 0.0}, {"ckpt": "400", "strength": 1.0}, {"ckpt": "-1", "strength": 1.0}]
        rec = evaluate.recommend("character", imgs, {"ccip_diff": [0.40, 0.18, 0.14], "copy_sim": [0.5, 0.6, 0.55]})
        assert rec is not None and rec["ckpt"] == "-1"
    finally:
        p.close()


def test_optimizer_presets_warnings_and_skip_blocks(tmp_path):
    # Prodigy allows LR up to 2.0, warns when LR is tiny
    v_prodigy = {**presets.defaults("sdxl", "character", "illustrious", 20, 16000),
                 "optimizer_type": "Prodigy", "learning_rate": 1.0, "lr_scheduler": "constant"}
    assert presets.validate("sdxl", v_prodigy) == []
    assert presets.setting_warnings("sdxl", v_prodigy) == []

    v_prodigy_low = {**v_prodigy, "learning_rate": 1e-4}
    assert any("1.0" in w for w in presets.setting_warnings("sdxl", v_prodigy_low))

    # ScheduleFree warns when paired with decaying scheduler
    v_sf = {**presets.defaults("anima", "character", "anima", 20, 16000),
            "optimizer_type": "AdamWScheduleFree", "lr_scheduler": "cosine"}
    assert any("constant" in w for w in presets.setting_warnings("anima", v_sf))

    # gradient_checkpointing_skip_blocks validation + TOML emission for Anima
    v_skip = {**presets.defaults("anima", "character", "anima", 20, 24000), "gradient_checkpointing_skip_blocks": 8}
    assert presets.validate("anima", v_skip) == []
    assert presets.validate("anima", {**v_skip, "gradient_checkpointing_skip_blocks": 99})
    run_dir = tmp_path / "run_anima"
    (run_dir / "dataset").mkdir(parents=True)
    snap = {"output_name": "a", "engine": "sd-scripts", "kind": "character", "trigger": "chr_a",
            "model": {"family": "anima", "variant": "anima", "files": {"ckpt": "d.safetensors", "te": "t.safetensors", "vae": "v.safetensors"}},
            "values": v_skip, "items": []}
    training.build_commands(snap, run_dir, resume=None)
    toml_txt = (run_dir / "train.toml").read_text(encoding="utf-8")
    assert "gradient_checkpointing_skip_blocks = 8" in toml_txt


def test_torch_compile_graph_node():
    model = {"family": "sdxl", "variant": "illustrious", "files": {}}
    staged = {"ckpt": "c.safetensors", "ppm": False}
    s_off = {"steps": 20, "cfg": 5, "sampler": "euler", "scheduler": "normal"}
    g_off = evaluate.build_t2i(model, staged, [], "a", "", 1, 1024, 1024, s_off, "p")
    assert "5tc" not in g_off and g_off["6"]["inputs"]["model"] == ["1", 0]

    s_on = {**s_off, "compile": "on"}
    g_on = evaluate.build_t2i(model, staged, [], "a", "", 1, 1024, 1024, s_on, "p")
    assert g_on["5tc"]["class_type"] == "TorchCompileModel"
    assert g_on["5tc"]["inputs"] == {"model": ["1", 0], "backend": "inductor"}
    assert g_on["6"]["inputs"]["model"] == ["5tc", 0]

    # MiniMax H3-Image also wraps model when compile=on
    h3_model = {"family": "h3_image", "variant": "h3_image", "files": {}}
    h3_staged = {"dit": "d.safetensors", "te": "t.safetensors", "vae": "v.safetensors", "dtype": "default"}
    g_h3 = evaluate.build_t2i(h3_model, h3_staged, [], "a", "", 1, 2048, 2048, s_on, "p")
    assert g_h3["5tc"]["class_type"] == "TorchCompileModel"
    assert g_h3["6"]["inputs"]["model"] == ["5tc", 0]


def test_tagger_selection_cache_keys_and_worker_staged_vram(monkeypatch):
    # Default tagger keeps exact legacy 3-segment cache key
    k_def = analysis.ai_key("a" * 64, None, tagger="wd14_eva02")
    k_cam = analysis.ai_key("a" * 64, None, tagger="camie-tagger-v2")
    k_pix = analysis.ai_key("a" * 64, None, tagger="pixai-tagger-v0.9")
    assert k_def == f"{analysis.ANALYZER_VERSION}:{'a' * 24}:full"
    assert k_cam.endswith(":camie-tagger-v2") and k_pix.endswith(":pixai-tagger-v0.9")
    assert analysis._other_image(k_def, k_cam)
    assert not analysis._other_image(f"ai-3:{'a' * 24}:full", k_def)

    # Worker staged VRAM release: release_stage2 leaves qwen alone; release_qwen leaves siglip alone
    spec = importlib.util.spec_from_file_location("test_aw", config.APP_DIR / "worker" / "analysis_worker.py")
    aw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aw)
    m = aw.Models()
    m.siglip, m.frcnn, m.maskrcnn, m.alt_tagger, m.qwen = "s", "f", "m", ("camie", "t"), "q"
    m.release_stage2()
    assert m.siglip is None and m.frcnn is None and m.maskrcnn is None and m.alt_tagger is None
    assert m.qwen == "q"
    m.siglip = "s2"
    m.release_qwen()
    assert m.qwen is None and m.siglip == "s2"


def test_extra_router_endpoints():
    client = TestClient(server.app)
    r_logs = client.get("/api/app_logs")
    assert r_logs.status_code == 200

    r_sp = client.get("/api/comfy/speedup")
    assert r_sp.status_code == 200
    sp = r_sp.json()
    assert "installed" in sp and "triton" in sp["installed"] and "sage" in sp["installed"]

    r_tg = client.get("/api/analysis/tagger")
    assert r_tg.status_code == 200 and r_tg.json()["current"] == "wd14_eva02"
    r_put = client.put("/api/analysis/tagger", json={"tagger": "camie-tagger-v2"})
    assert r_put.status_code == 200 and r_put.json()["current"] == "camie-tagger-v2"
    r_bad = client.put("/api/analysis/tagger", json={"tagger": "nonexistent"})
    assert r_bad.status_code == 400
    # restore default
    client.put("/api/analysis/tagger", json={"tagger": "wd14_eva02"})
