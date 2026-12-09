"""Fixes to the 2026-12-09 additions: the cases that failed or went wrong in practice.

- Post-Hoc EMA: sigma_rel above 1/sqrt(12) has no solution in lora_post_hoc_ema.py and always failed.
- gradient_checkpointing_skip_blocks: Anima 2B has 28 blocks (40 only for Anima 2.9B); more fails after loading.
- torch.compile asked for by one image-page request without Triton failed in the middle of sampling.
- PixAI rating model: the material analysis looked for it in another place than the i2t worker (downloaded twice).
- 16-bit images: the 8-bit conversion dropped EXIF (no rotation) and the transparent grey (black, not white).
- sageattention: installed at the tested version only, from a wheel (no source build).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lorastudio import addons, config, ema, fastcheck, imagegen, masks, presets  # noqa: E402
from lorastudio.store import Project  # noqa: E402


def _worker():
    spec = importlib.util.spec_from_file_location("analysis_worker_neon", ROOT / "worker" / "analysis_worker.py")
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    return w


# ---------------------------------------------------------------- Post-Hoc EMA sigma_rel

def _gamma_roots(sigma_rel: float) -> np.ndarray:
    # the cubic of lora_post_hoc_ema.sigma_rel_to_gamma (Algorithm 2 of arXiv 2312.02696)
    t = sigma_rel ** -2
    r = np.roots([1, 7, 16 - t, 12 - t])
    return r[np.isreal(r) & (r.real >= 0)]


def test_sigma_rel_limit_is_inside_what_the_script_can_solve():
    script = (config.ROOT / "engines" / "musubi-tuner" / "src" / "musubi_tuner" / "lora_post_hoc_ema.py")
    if script.is_file():   # the same equation as the bundled script
        assert "coeffs = [1, 7, 16 - t, 12 - t]" in script.read_text(encoding="utf-8")
    assert _gamma_roots(ema.SIGMA_REL_MAX).size > 0
    assert _gamma_roots(0.3).size == 0      # what the page used to accept (up to 0.5): no solution, the script fails


def test_sigma_rel_out_of_range_is_refused_before_running(tmp_path):
    p = Project(tmp_path / "proj")
    try:
        with p.tx() as db:
            rid = db.execute("INSERT INTO runs(created, status, name, config, run_dir) VALUES(?,?,?,?,?)",
                             (time.time(), "done", "r1", json.dumps({"output_name": "x"}), str(tmp_path / "run"))).lastrowid
        with pytest.raises(ValueError, match="sigma_rel"):
            ema.merge_run_checkpoints(p, rid, None, sigma_rel=0.3)
    finally:
        p.close()


# ---------------------------------------------------------------- gradient_checkpointing_skip_blocks

def test_skip_blocks_limit_follows_the_model_block_count():
    v = presets.defaults("anima", "character", "anima", 20, 24000)
    assert presets.validate("anima", {**v, "gradient_checkpointing_skip_blocks": 28}, "anima") == []
    assert presets.validate("anima", {**v, "gradient_checkpointing_skip_blocks": 29}, "anima")       # 2B: 28 blocks
    v29 = presets.defaults("anima", "character", "anima29", 20, 24000)
    assert presets.validate("anima", {**v29, "gradient_checkpointing_skip_blocks": 40}, "anima29") == []
    assert presets.validate("anima", {**v29, "gradient_checkpointing_skip_blocks": 41}, "anima29")
    bridge = (ROOT / "lorastudio" / "bridges" / "anima_blocks.py").read_text(encoding="utf-8")
    assert re.search(r"^ENGINE_BLOCKS = 28$", bridge, re.M)   # the engine's fixed count, the 2B limit


# ---------------------------------------------------------------- torch.compile without Triton

def test_request_torch_compile_needs_triton(monkeypatch):
    form = {"sampling": {"compile": "on"}}
    monkeypatch.setattr(imagegen, "attention_installed", lambda: {"sage": False, "flash": False, "triton": False})
    assert any("Triton" in e for e in imagegen.check_extras(form, None))
    assert imagegen.check_extras({"sampling": {"compile": "off"}}, None) == []
    monkeypatch.setattr(imagegen, "attention_installed", lambda: {"sage": False, "flash": False, "triton": True})
    assert imagegen.check_extras(form, None) == []


# ---------------------------------------------------------------- PixAI rating model shared with i2t

def test_pixai_rating_model_is_the_file_the_i2t_worker_uses(tmp_path, monkeypatch):
    w = _worker()
    monkeypatch.setattr(w, "emit", lambda obj: None)
    fake = types.ModuleType("i2t")
    fake.MODELS_DIR = None
    fake.RATING_MODEL_PATH = None
    fake.WD14Tagger = lambda name, cpu_only=False: ("tagger", name)
    monkeypatch.setitem(sys.modules, "i2t", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    m = w.Models()
    m.torch, m.device = object(), "cpu"
    md = tmp_path / "models_i2t"
    m.get_alt_tagger("pixai-tagger-v0.9", str(tmp_path), str(md))
    assert fake.RATING_MODEL_PATH == md / "rating" / "anime_rating_mobilenetv3.onnx"
    worker_src = (ROOT / "worker" / "i2t_worker.py").read_text(encoding="utf-8")
    assert 'RATING_MODEL_PATH = MODELS_DIR / "rating" / "anime_rating_mobilenetv3.onnx"' in worker_src


# ---------------------------------------------------------------- 16-bit images: EXIF and transparency kept

def _grey16_png(path: Path, transparent: int | None = None, orientation: int | None = None) -> None:
    a = np.full((32, 64), 40000, dtype=np.uint16)
    a[:, :16] = 1234                                    # the left strip is the transparent grey
    im = Image.fromarray(a)                             # uint16 -> I;16
    assert im.mode == "I;16"
    kw = {}
    if transparent is not None:
        kw["transparency"] = transparent
    if orientation is not None:
        ex = Image.Exif()
        ex[0x0112] = orientation
        kw["exif"] = ex.tobytes()
    im.save(path, "PNG", **kw)


@pytest.mark.parametrize("conv", ["server", "worker"])
def test_16bit_transparent_grey_goes_on_white(tmp_path, conv):
    f = tmp_path / "t16.png"
    _grey16_png(f, transparent=1234)
    to8 = fastcheck.to_8bit if conv == "server" else _worker().to_8bit
    with Image.open(f) as im:
        im.load()
        if "transparency" not in im.info:
            pytest.skip("this Pillow does not keep tRNS on 16-bit grey PNGs")
        out = masks.on_white(ImageOps.exif_transpose(to8(im)))
    px = np.asarray(out.convert("RGB"))
    assert (px[:, :16] == 255).all()                   # transparent part: white, not black
    assert abs(int(px[0, 40, 0]) - round(40000 / 257)) <= 1   # the rest keeps its grey


@pytest.mark.parametrize("conv", ["server", "worker"])
def test_16bit_exif_rotation_is_kept(tmp_path, conv):
    f = tmp_path / "r16.png"
    _grey16_png(f, orientation=6)
    to8 = fastcheck.to_8bit if conv == "server" else _worker().to_8bit
    with Image.open(f) as im:
        im.load()
        if im.getexif().get(0x0112) != 6:
            pytest.skip("this Pillow does not read EXIF from PNG")
        out = ImageOps.exif_transpose(to8(im))
    assert out.size == (32, 64)                         # rotated, as the 8-bit path does


# ---------------------------------------------------------------- sageattention pinned, wheel only

def test_sageattention_install_is_pinned_and_wheel_only(tmp_path, monkeypatch):
    py = tmp_path / "python.exe"
    py.write_text("")
    monkeypatch.setattr(config, "COMFY_PYTHON", py)
    from lorastudio import evaluate
    monkeypatch.setattr(evaluate.comfy, "stop", lambda *a, **k: None)
    monkeypatch.setattr(addons, "_uv", lambda: "uv")
    monkeypatch.setattr(addons, "_uv_env", lambda: {})
    calls, done = [], threading.Event()

    class R:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return R()

    monkeypatch.setattr(addons.subprocess, "run", fake_run)
    monkeypatch.setattr(addons.bus, "publish",
                        lambda *a, **k: done.set() if k.get("state") in ("done", "failed") else None)
    monkeypatch.setitem(addons._speedup, "state", "idle")
    addons.start_comfy_speedup(include_sage=True)
    assert done.wait(10)
    sage = [c for c in calls if any(x.startswith("sageattention") for x in c)]
    assert sage and all("sageattention==1.0.6" in c and "--only-binary" in c for c in sage)
    assert addons._speedup["state"] == "done"


# ---------------------------------------------------------------- EMA defaults: a real average, shown before merging

def _lora(path: Path, val: float) -> None:
    w = np.full((2, 2), val, dtype=np.float32).tobytes()
    a = np.array(4.0, dtype=np.float32).tobytes()
    hdr = json.dumps({
        "lora_unet_block0.lora_down.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, len(w)]},
        "lora_unet_block0.alpha": {"dtype": "F32", "shape": [], "data_offsets": [len(w), len(w) + len(a)]},
    }).encode("utf-8")
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr + w + a)


def _merged_value(path: Path) -> float:
    b = path.read_bytes()
    n = int.from_bytes(b[:8], "little")
    hdr = json.loads(b[8:8 + n])
    s, e = hdr["lora_unet_block0.lora_down.weight"]["data_offsets"]
    return float(np.frombuffer(b[8 + n + s:8 + n + e], dtype=np.float32)[0])


def test_default_ema_settings_really_average_four_saves():
    for w in (ema.merge_weights(4, ema.DEFAULT_SIGMA_REL), ema.merge_weights(4, None, ema.DEFAULT_BETA)):
        assert abs(sum(w) - 1) < 1e-9
        assert max(w) < 0.6                              # not a copy of one version
    assert max(ema.merge_weights(4, 0.05)) > 0.99         # the old default: the newest file alone


@pytest.mark.parametrize("mode", ["sigma", "beta"])
def test_shown_weights_are_what_the_script_merges(tmp_path, mode):
    if not ema.available():
        pytest.skip("envs/train or musubi-tuner lora_post_hoc_ema.py not installed")
    p = Project(tmp_path / "proj")
    try:
        run_dir = tmp_path / "run"
        out = run_dir / "output"
        out.mkdir(parents=True)
        snap = {"output_name": "t", "engine": "sd-scripts", "kind": "character",
                "model": {"family": "sdxl", "variant": "illustrious", "files": {}}, "values": {}, "items": []}
        with p.tx() as db:
            rid = db.execute("INSERT INTO runs(created, status, name, config, run_dir) VALUES(?,?,?,?,?)",
                             (time.time(), "done", "r", json.dumps(snap), str(run_dir))).lastrowid
        vals = [1.0, 10.0, 100.0, 1000.0]
        paths = []
        for k, v in enumerate(vals):
            f = out / f"t-step{(k + 1) * 100}.safetensors"
            _lora(f, v)
            paths.append(str(f))
            with p.tx() as db:
                db.execute("INSERT INTO checkpoints(run_id, step, path, kind, created) VALUES(?,?,?,?,?)",
                           (rid, (k + 1) * 100, str(f), "lora", time.time()))
        kw = {"sigma_rel": ema.DEFAULT_SIGMA_REL} if mode == "sigma" else {"sigma_rel": None, "beta": ema.DEFAULT_BETA}
        res = ema.merge_run_checkpoints(p, rid, paths, **kw)
        expect = sum(w * v for w, v in zip(res["weights"], vals))
        assert abs(_merged_value(Path(res["path"])) - expect) <= 1e-3 * expect
    finally:
        p.close()


def test_page_weights_match_the_server(tmp_path):
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    js = (ROOT / "lorastudio" / "static" / "extra_ui.js").read_text(encoding="utf-8")
    m = re.search(r"^function emaWeights\(.*?^}\n", js, re.M | re.S)
    assert m
    cases = [(4, 0.25, 0.5), (4, 0.05, 0.5), (8, 0.15, 0.5), (3, None, 0.5), (4, None, 0.95), (4, 0.3, 0.5)]
    script = tmp_path / "w.js"
    script.write_text(m.group(0) + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map(c => emaWeights(...c))));\n",
                      encoding="utf-8")
    got = json.loads(subprocess.run([node, str(script)], capture_output=True, text=True, check=True).stdout)
    for (n, s, b), w in zip(cases, got):
        if s is not None and s > 1 / 12 ** 0.5:
            assert w is None                              # no solution: the page says so instead of merging
        else:
            assert np.allclose(w, ema.merge_weights(n, s, b), atol=1e-9)


# ---------------------------------------------------------------- tagger fixed per project

def test_tagger_is_fixed_per_project(tmp_path):
    from lorastudio import analysis
    # through analysis's own config module: other tests reload the package, so the config imported at the top of
    # this file may not be the one analysis reads
    s = analysis.config.settings()
    before = s.get("analysis_tagger")
    try:
        analysis.set_tagger("wd14_eva02")
        old = Project(tmp_path / "old")              # analysed with WD14 before the tagger was recorded
        new = Project(tmp_path / "new")              # not analysed yet
        try:
            src = tmp_path / "a.png"
            Image.new("RGB", (8, 8), "white").save(src)
            iid, _ = old.add_image_file(src, "a.png", "a" * 64)
            old.set_fields(iid, ai_key=analysis.ai_key("a" * 64, None, tagger="wd14_eva02"))

            analysis.set_tagger("camie-tagger-v2")
            assert analysis.project_tagger(old) == "wd14_eva02"        # images added now are tagged like the rest
            assert analysis.project_tagger(new) == "camie-tagger-v2"   # the setting is for projects starting now
            analysis.set_tagger("pixai-tagger-v0.9")
            assert analysis.project_tagger(new) == "camie-tagger-v2"   # fixed from its first analysis
            assert analysis.project_tagger(old) == "wd14_eva02"
        finally:
            old.close()
            new.close()
    finally:
        s.set("analysis_tagger", before or "wd14_eva02")
