"""参照画像 (SnapRef) on the image page: Anima through ComfyUI-ppm's Anima Reference, MOSS-Image through the SnapRef
Moss node.  What can go wrong without anyone noticing: a reference adapter offered as a LoRA (it is not one), the
pictures read by the wrong node or not at all, a cut-out picture losing its transparency, a request that names an
adapter which does not know the chosen mode, the node pack missing on a PC without git, and the adapter download
leaving a "model" behind.  ComfyUI is simulated and the adapter files are made-up headers shaped like the published
ones (read from Hugging Face on 2026-12-06): nothing here runs a model (unverified on a GPU).
"""
from __future__ import annotations

import io
import json
import struct
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

T = {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
# the metadata of the published files (snapref_v2s_pre1 / snapref_v2a / snapref_moss_v1_pre1), shortened
V2S = {"anima_ref_kv": json.dumps({"format": "anima_ref_kv/1", "base": "anima-base-v1.0.safetensors", "ref_t": 10,
                                   "modes": ["cs", "char", "style"], "branches": {"style": {"stream": "ref", "modes": ["style"]}}})}
V2A = {"anima_ref_kv": json.dumps({"format": "anima_ref_kv/1", "ref_t": 10, "modes": ["cs", "char"]})}
V1 = {"anima_ref_kv": json.dumps({"format": "anima_ref_kv/1", "ref_t": 10})}   # the first files name no modes
MOSS_META = {"snapref": json.dumps({"format": "snapref-moss/1", "wiring": "TA", "layers": 42, "rank": 64, "alpha": 64.0,
                                    "dim": 3072, "heads": 24, "release": "SnapRef Moss PRE1"})}
ANIMA_KEYS = ["anima_ref_kv.ref.blocks.0.self_attn.q_proj.lora_down", "anima_ref_kv.ref.blocks.0.self_attn.q_proj.lora_up",
              "anima_ref_kv.ref.blocks.0.self_attn.q_proj.alpha", "anima_ref_kv.mode_embed"]
MOSS_KEYS = ["read.layers.0.q.A", "read.layers.0.q.B", "draw.layers.0.o.A", "draw.layers.0.o.B", "lam", "role"]


def _st(path: Path, keys, meta: dict | None = None) -> Path:
    hdr = {k: T for k in keys}
    if meta:
        hdr["__metadata__"] = meta
    raw = json.dumps(hdr).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    lib = getattr(sys.modules.get("lorastudio.models"), "library", None)
    if lib is not None:   # as the page's 再読み込み: the adapters are looked for again
        lib.forget_refs()
    return path


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LORASTUDIO_DATA", str(tmp_path / "データ 空白"))
    for m in [m for m in sys.modules if m.startswith("lorastudio")]:
        del sys.modules[m]
    from lorastudio import config, imagegen, models
    config._settings = None
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    mdir = tmp_path / "models"

    def model(name, variant, dit_keys):
        files = {"ckpt": str(_st(mdir / "diffusion_models" / f"{name}.safetensors", dit_keys)),
                 "te": str(_st(mdir / "text_encoders" / f"{name}_te.safetensors", ["x.weight"])),
                 "vae": str(_st(mdir / "vae" / f"{name}_vae.safetensors", ["y.weight"]))}
        return models.registry.add(name, variant, files)
    anima = model("anima", "anima", ["net.llm_adapter.x", "net.blocks.0.self_attn.q_proj.weight"])
    moss = model("moss_base", "moss_image_base", ["shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight"])
    sft = model("moss_sft", "moss_image_sft", ["shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight"])
    sdxl = models.registry.add("sdxl", "illustrious", {"ckpt": str(_st(
        mdir / "checkpoints" / "sdxl.safetensors",
        ["conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight", "model.diffusion_model.input_blocks.0.0.weight"]))})

    class Runner:
        def enqueue_task(self, owner, label, fn, on_cancel=None):
            return SimpleNamespace()
    return SimpleNamespace(tmp=tmp_path, models=mdir, ig=imagegen, anima=anima, moss=moss, sft=sft, sdxl=sdxl, runner=Runner())


def _png(mode="RGB", size=(40, 60), hole=False) -> bytes:
    im = Image.new(mode, size, (200, 30, 30, 255) if mode == "RGBA" else (200, 30, 30))
    if hole:   # a transparent corner whose stored colour is black
        for x in range(10):
            for y in range(10):
                im.putpixel((x, y), (0, 0, 0, 0))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def _ref(env, n=1, **kw):
    names = [env.ig.save_ref(_png(size=(40 + i, 60)))["name"] for i in range(n)]
    return {"images": [{"name": x, "weight": 1} for x in names], "mode": "cs", "strength": 1, "fidelity": 1, "adapter": "", **kw}


def _form(model, **kw):
    return {"model_id": model["id"], "positive": "1girl, sitting, bench, park", "negative": "lowres", "loras": [],
            "width": 1024, "height": 1024, "count": 1, "seed": 5, "sampling": {}, **kw}


# ------------------------------------------------------------------ what the file is
def test_a_reference_adapter_is_not_a_lora_and_not_a_model(env):
    from lorastudio import models, remote
    v2s = _st(env.models / "loras" / "snapref_v2s_pre1.safetensors", ANIMA_KEYS, V2S)
    v1 = _st(env.models / "loras" / "sub" / "snapref_v1a.safetensors", ANIMA_KEYS, V1)
    moss = _st(env.models / "snapref_moss" / "snapref_moss_v1_pre1.safetensors", MOSS_KEYS, MOSS_META)
    lora = _st(env.models / "loras" / "anima_chara.safetensors", ["lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"],
               {"ss_base_model_version": "anima"})
    scan = models.library.scan()
    refs = {Path(r["path"]).name: r for r in scan["ref_adapters"]}
    assert set(refs) == {v2s.name, v1.name, moss.name}
    assert refs[v2s.name]["family"] == "anima" and refs[v2s.name]["modes"] == ["cs", "char", "style"]
    assert refs[v1.name]["modes"] == ["cs"]                                   # no modes named: the character with its style
    assert refs[moss.name]["family"] == "moss_image" and refs[moss.name]["label"] == "SnapRef Moss PRE1"
    assert [Path(x["path"]).name for x in scan["loras"]] == [lora.name]       # never offered in a LoRA row
    assert not any(Path(c["path"]).name in refs for c in scan["checkpoints"])
    # someone naming it as a LoRA anyway is told what it is (and a wrong family is still refused)
    d = models.detect_lora(v2s)
    assert d["family"] == "anima" and "参照アダプター" in d["evidence"]
    # a link to one / a dropped file: saved where its node reads it, not refused and not taken for a LoRA
    for path, dest in ((v2s, "loras"), (moss, "snapref_moss")):
        cls = remote.classify_header(models.read_safetensors_header(path), path.name)
        assert cls["ok"] and cls["kind"] == "ref" and cls["dest"] == dest
    assert models.ref_adapter({"anima_ref_kv": "not json"}) is None and models.ref_adapter({}) is None


def test_the_adapters_are_not_looked_for_on_every_form_check(env, monkeypatch):
    """The form is checked on every keystroke: the LoRA folders are walked when the page scans, not each time."""
    from lorastudio import models, snapref
    _st(env.models / "loras" / "snapref_v2a.safetensors", ANIMA_KEYS, V2A)
    assert [a["name"] for a in snapref.adapters("anima")] == ["snapref_v2a"]
    walks = []
    with monkeypatch.context() as m:
        m.setattr(models.library, "_files_in", lambda folder: walks.append(folder) or [])
        for _ in range(3):
            assert env.ig.check(_form(env.anima, ref=_ref(env)))["errors"] == []
            assert env.ig.ref_view(_form(env.anima), env.anima)["chosen"]
    assert walks == []
    raw = (env.models / "loras" / "snapref_v2a.safetensors").read_bytes()
    (env.models / "loras" / "copied_by_hand.safetensors").write_bytes(raw)    # put there while the page is open
    assert len(snapref.adapters("anima")) == 1
    assert len(models.library.scan()["ref_adapters"]) == 2 and len(snapref.adapters("anima")) == 2   # 再読み込み


def test_the_adapter_that_knows_the_mode_is_used(env):
    from lorastudio import snapref
    v2a = _st(env.models / "loras" / "snapref_v2a.safetensors", ANIMA_KEYS, V2A)
    assert snapref.pick("anima", "cs")["path"] == str(v2a)
    assert snapref.pick("anima", "style") is None                             # v2a has no style mode
    assert snapref.pick("moss_image", "cs") is None
    v2s = _st(env.models / "loras" / "snapref_v2s_pre1.safetensors", ANIMA_KEYS, V2S)
    assert snapref.pick("anima", "style")["path"] == str(v2s)
    assert snapref.pick("anima", "cs")["path"] == str(v2s)                    # the one with the most modes first
    assert snapref.pick("anima", "char", str(v2a))["path"] == str(v2a)        # the one chosen in the form, when it knows the mode
    assert snapref.pick("anima", "style", str(v2a))["path"] == str(v2s)       # ... else one that does


# ------------------------------------------------------------------ the form
def test_checks_say_what_is_missing(env):
    ig = env.ig
    ref = _ref(env)
    assert ig.check(_form(env.anima))["errors"] == []                          # no pictures: nothing asked
    e = ig.check(_form(env.anima, ref=ref))["errors"]
    assert len(e) == 1 and "参照アダプター" in e[0] and "SnapRef v2s PRE1" in e[0]   # says what to add
    e = ig.check(_form(env.sdxl, ref=ref))["errors"]
    assert any("Anima と MOSS-Image" in x for x in e)                         # not silently left out on another model
    _st(env.models / "loras" / "snapref_v2a.safetensors", ANIMA_KEYS, V2A)
    assert ig.check(_form(env.anima, ref=ref))["errors"] == []
    e = ig.check(_form(env.anima, ref={**ref, "mode": "style"}))["errors"]
    assert len(e) == 1 and "画風だけ" in e[0]
    gone = {**ref, "images": [{"name": "ref_0000.png", "weight": 1}]}
    assert any("見つかりません" in x for x in ig.check(_form(env.anima, ref=gone))["errors"])
    chk = ig.check(_form(env.anima, ref=ref, regions={"left": "red hair", "right": ""}))
    assert chk["errors"] == [] and any("左右で描き分ける" in n for n in chk["notes"])
    # MOSS-Image: four pictures at most, the adapter of its own, and what is not known is said
    _st(env.models / "snapref_moss" / "snapref_moss_v1_pre1.safetensors", MOSS_KEYS, MOSS_META)
    chk = ig.check(_form(env.sft, ref=_ref(env, 5)))
    assert any("4 枚まで" in x for x in chk["errors"])
    chk = ig.check(_form(env.sft, ref=ref))
    assert chk["errors"] == [] and any("Base で作られた" in n for n in chk["notes"]) and any("背景" in n for n in chk["notes"])
    assert not any("Base で作られた" in n for n in ig.check(_form(env.moss, ref=ref))["notes"])


def test_the_form_keeps_one_shape(env):
    from lorastudio import snapref
    assert snapref.clean(None) is None and snapref.clean({"images": []}) is None and snapref.clean("x") is None
    c = snapref.clean({"images": [{"name": "..\\..\\ref_a.png", "weight": "9"}, {"name": "ref_a.png"}, {"weight": 1}, "x"],
                       "mode": "everything", "strength": "abc", "fidelity": -3})
    assert c == {"images": [{"name": "ref_a.png", "weight": 2.0}], "mode": "cs", "strength": 1.0, "fidelity": 0.0, "adapter": ""}


def test_a_request_keeps_the_pictures_and_the_adapter(env):
    ig = env.ig
    v2s = _st(env.models / "loras" / "snapref_v2s_pre1.safetensors", ANIMA_KEYS, V2S)
    ref = _ref(env, 2, mode="style", strength=0.8, fidelity=0.6)
    s = ig.submit(_form(env.anima, ref=ref, regions={"left": "a", "right": "b"}), env.runner)["settings"]
    assert s["ref"]["adapter"] == str(v2s) and s["ref"]["adapter_name"] == "snapref_v2s_pre1"
    assert s["ref"]["mode"] == "style" and s["ref"]["strength"] == 0.8 and s["ref"]["fidelity"] == 0.6
    assert [im["name"] for im in s["ref"]["images"]] == [im["name"] for im in ref["images"]]
    assert "regions" not in s                                                 # not together with the reference node
    assert "ref" not in ig.submit(_form(env.anima, ref={**ref, "strength": 0}), env.runner)["settings"]   # 0 = off
    assert "ref" not in ig.submit(_form(env.anima), env.runner)["settings"]
    # copied into a material project: said that the pictures do not come along
    from lorastudio import config, store
    e = ig.submit(_form(env.anima, ref=ref), env.runner)
    r = ig.copy_to_project(store.ProjectManager(config.PROJECTS_DIR), e["id"], None, "キャラ")
    assert any("参照画像はコピーしていません" in n for n in r["notes"])


def test_moss_reference_uses_the_adapters_own_sampling(env):
    """SnapRef Moss was evaluated at 28 steps / CFG 4 / euler; the 8-step LoRA (CFG 1) only when chosen in 詳細."""
    ig = env.ig
    _st(env.models / "snapref_moss" / "snapref_moss_v1_pre1.safetensors", MOSS_KEYS, MOSS_META)
    plain, _ = ig.request_sampling(env.moss, _form(env.moss))
    assert (plain["steps"], plain["cfg"], plain["sampler"]) == (25, 2.5, "er_sde")
    ds, edit = ig.request_sampling(env.moss, _form(env.moss, ref=_ref(env)))
    assert edit is None and (ds["steps"], ds["cfg"], ds["sampler"], ds["scheduler"]) == (28, 4.0, "euler", "simple")
    s = ig.submit(_form(env.moss, ref=_ref(env), sampling={"steps": 40}), env.runner)["settings"]
    assert s["sampling"]["steps"] == 40 and s["sampling"]["cfg"] == 4.0       # what the user set is kept
    # Anima: the model's own sampling
    _st(env.models / "loras" / "snapref_v2a.safetensors", ANIMA_KEYS, V2A)
    assert ig.request_sampling(env.anima, _form(env.anima, ref=_ref(env)))[0] == ig.request_sampling(env.anima, _form(env.anima))[0]


# ------------------------------------------------------------------ the pictures
def test_a_cut_out_picture_keeps_its_transparency(env):
    from lorastudio import snapref
    from lorastudio.evaluate import COMFY_INPUT
    ig = env.ig
    cut = ig.save_ref(_png("RGBA", hole=True))
    solid = ig.save_ref(_png("RGBA"))                                         # an alpha channel with nothing transparent
    assert cut["transparent"] and not solid["transparent"]
    assert cut["name"].startswith("ref_") and cut["name"] != solid["name"]
    with Image.open(ig.ref_file(cut["name"])) as im:
        assert im.mode == "RGBA" and im.getpixel((0, 0))[3] == 0
    with Image.open(ig.ref_file(solid["name"])) as im:
        assert im.mode == "RGB"
    assert ig.ref_file("../" + cut["name"]) == ig.ref_file(cut["name"]) and ig.ref_file("x.png") is None
    with pytest.raises(ValueError):
        ig.save_ref(b"not an image")
    # MOSS-Image: the file as it is (LoadImage's mask is the transparent part); Anima: on white, not on the black
    # a PNG stores under its transparent part
    src = ig.ref_file(cut["name"])
    m = snapref.stage_image(src, "moss_image")
    a = snapref.stage_image(src, "anima")
    assert m == cut["name"] and a != m and set(snapref.staged_names(cut["name"])) == {m, a}
    with Image.open(COMFY_INPUT / m) as im:
        assert im.mode == "RGBA"
    with Image.open(COMFY_INPUT / a) as im:
        assert im.mode == "RGB" and im.getpixel((0, 0)) == (255, 255, 255) and im.getpixel((30, 30)) == (200, 30, 30)
    before = (COMFY_INPUT / a).stat().st_mtime_ns
    assert snapref.stage_image(src, "anima") == a and (COMFY_INPUT / a).stat().st_mtime_ns == before   # not made again


def test_deleting_a_result_removes_only_pictures_nothing_else_uses(env):
    ig = env.ig
    _st(env.models / "loras" / "snapref_v2a.safetensors", ANIMA_KEYS, V2A)
    shared, own = _ref(env)["images"][0], ig.save_ref(_png(size=(80, 80)))["name"]
    a = ig.submit(_form(env.anima, ref={"images": [shared, {"name": own, "weight": 1}]}), env.runner)
    b = ig.submit(_form(env.anima, ref={"images": [shared]}), env.runner)
    ig._update(a["id"], status="done")
    ig._update(b["id"], status="done")
    assert ig.delete(a["id"])
    assert ig.ref_file(own) is None and ig.ref_file(shared["name"])           # the other request still uses it
    ig.save_form({"ref": {"images": [shared]}})
    assert ig.delete(b["id"]) and ig.ref_file(shared["name"])                 # ... and so does the form
    # at startup: pictures put in and taken out again without generating go; the form's and the newest stay
    import os
    old, new = ig.save_ref(_png(size=(90, 90)))["name"], ig.save_ref(_png(size=(91, 91)))["name"]
    for name in (old, shared["name"]):
        os.utime(ig.ref_file(name), (1, 1))
    ig.recover()
    assert ig.ref_file(old) is None and ig.ref_file(shared["name"]) and ig.ref_file(new)


# ------------------------------------------------------------------ the graph
S = {"steps": 20, "cfg": 4.0, "sampler": "euler", "scheduler": "simple"}
STAGED = {"ckpt": "m.safetensors", "dit": "d.safetensors", "te": "t.safetensors", "vae": "v.safetensors", "ppm": True}


def _g(fam, variant, ref, prompt="1girl", **kw):
    from lorastudio.evaluate import build_t2i
    return build_t2i({"family": fam, "variant": variant}, dict(STAGED), [("l.safetensors", 0.8)], prompt, "lowres", 1, 1024, 1024,
                     dict(S), "x", lora_clip=True, ref=ref, **kw)


def _one(g, t):
    hits = [(k, n) for k, n in g.items() if n["class_type"] == t]
    assert len(hits) == 1, (t, len(hits))
    return hits[0]


def _types(g):
    return {n["class_type"] for n in g.values()}


REF2 = {"adapter": "lsg_1\\snapref.safetensors", "images": [{"image": "ref_a_w.png", "weight": 1.0}, {"image": "ref_b_w.png", "weight": 0.5}],
        "mode": "char", "strength": 1.0, "fidelity": 1.0}


def test_anima_graph_goes_through_the_reference_node():
    g = _g("anima", "anima", REF2, prompt="1girl, (hat:-1)")                 # with NegPip, as ComfyUI-ppm's example
    k, node = _one(g, "AnimaRefPPM")
    i = node["inputs"]
    negpip = _one(g, "CLIPNegPip")[0]
    assert i["model"] == [negpip, 0] and i["clip"] == [negpip, 1] and i["vae"] == ["1v", 0]
    assert i["positive"] == ["3", 0] and i["negative"] == ["4", 0]
    assert i["lora_name"] == REF2["adapter"] and i["mode"] == "character" and i["strength_norm"] == "reference count"
    # the pictures chained, each at its weight
    last = g[i["ppm_ref_cond"][0]]
    first = g[last["inputs"]["ppm_ref_cond"][0]]
    assert last["class_type"] == first["class_type"] == "ReferenceCondPPM" and "ppm_ref_cond" not in first["inputs"]
    assert (first["inputs"]["strength"], last["inputs"]["strength"]) == (1.0, 0.5)
    assert [g[n["inputs"]["image"][0]]["inputs"]["image"] for n in (first, last)] == ["ref_a_w.png", "ref_b_w.png"]
    ks = g["6"]["inputs"]
    assert ks["model"] == [k, 0] and ks["positive"] == [k, 1] and ks["negative"] == [k, 2]
    assert "AnimaRefGuidancePPM" not in _types(g)                             # fidelity 1: nothing more
    # fidelity below 1: through the guidance node; the overall strength scales every picture
    g = _g("anima", "anima", {**REF2, "mode": "style", "strength": 0.5, "fidelity": 0.6})
    gk, gn = _one(g, "AnimaRefGuidancePPM")
    assert gn["inputs"]["fidelity"] == 0.6 and gn["inputs"]["ref_guidance"] == 1.0 and gn["inputs"]["model"][0] == _one(g, "AnimaRefPPM")[0]
    assert g["6"]["inputs"]["model"] == [gk, 0] and g["6"]["inputs"]["negative"] == [gk, 2]
    assert _one(g, "AnimaRefPPM")[1]["inputs"]["mode"] == "style"
    assert sorted(n["inputs"]["strength"] for n in g.values() if n["class_type"] == "ReferenceCondPPM") == [0.25, 0.5]
    # the left / right prompts are left out with it; 白飛びを抑える comes after it
    g = _g("anima", "anima", REF2, regions=["red hair", "blue hair"], )
    assert "AttentionCouplePPM" not in _types(g)
    from lorastudio.evaluate import build_t2i
    g = build_t2i({"family": "anima", "variant": "anima"}, dict(STAGED), [], "1girl", "", 1, 1024, 1024, {**S, "rescale": "on"}, "x", ref=REF2)
    assert _one(g, "RescaleCFGPost")[1]["inputs"]["model"] == [_one(g, "AnimaRefPPM")[0], 0]


def test_moss_graph_reads_the_pictures_with_their_masks():
    ref = {"adapter": "lsg_1\\snapref_moss_v1_pre1.safetensors", "images": [{"image": f"ref_{i}.png", "weight": w} for i, w in enumerate((1.0, 0.25))],
           "mode": "cs", "strength": 1.2, "fidelity": 0.7}
    g = _g("moss_image", "moss_image_sft", ref)
    k, node = _one(g, "SnapRefMossAdvanced")
    i = node["inputs"]
    assert i["model"] == ["L0", 0] and i["vae"] == ["1v", 0] and i["adapter"] == ref["adapter"]   # after the LoRA
    assert (i["strength"], i["fidelity"], i["background"]) == (1.2, 0.7, "auto")
    assert (i["weight_1"], i["weight_2"]) == (1.0, 0.25) and "image_3" not in i
    for n in (1, 2):   # the picture and its mask (the transparent part) come from the same LoadImage
        assert i[f"image_{n}"][0] == i[f"mask_{n}"][0] and (i[f"image_{n}"][1], i[f"mask_{n}"][1]) == (0, 1)
        assert g[i[f"image_{n}"][0]] == {"class_type": "LoadImage", "inputs": {"image": f"ref_{n - 1}.png"}}
    # skip-layer guidance on block 22 over all the steps, also on SFT (as the adapter was evaluated), after the node
    sk, slg = _one(g, "SkipLayerGuidanceDiTSimple")
    assert slg["inputs"]["model"] == [k, 0] and slg["inputs"]["single_layers"] == "22" and slg["inputs"]["end_percent"] == 1.0
    assert g["6"]["inputs"]["model"] == [sk, 0] and g["6"]["inputs"]["positive"] == ["3", 0]
    five = {**ref, "images": [{"image": f"r{i}.png", "weight": 1.0} for i in range(5)]}
    assert "image_5" not in _one(_g("moss_image", "moss_image_base", five), "SnapRefMossAdvanced")[1]["inputs"]


def test_nothing_changes_where_the_pictures_are_not_read():
    for fam, variant in (("anima", "anima"), ("moss_image", "moss_image_sft"), ("moss_image", "moss_image_base"), ("sdxl", "illustrious")):
        plain = _g(fam, variant, None)
        assert _g(fam, variant, {**REF2, "strength": 0}) == plain             # strength 0: the model alone
        assert _g(fam, variant, {**REF2, "images": []}) == plain
        assert not {"AnimaRefPPM", "SnapRefMossAdvanced", "ReferenceCondPPM"} & _types(plain)
    assert _g("sdxl", "illustrious", REF2) == _g("sdxl", "illustrious", None)   # a family without reference pictures
    # a MOSS-Image edit LoRA editing the source image: the node refuses ComfyUI's own reference latents
    init = {"image": "src.png", "denoise": 0.6, "edit": "Moss-Image-Edit (chinoll)"}
    assert _g("moss_image", "moss_image_sft", REF2, init=init) == _g("moss_image", "moss_image_sft", None, init=init)


# ------------------------------------------------------------------ a request, with ComfyUI simulated
def _run(env, monkeypatch, model, ref, **loaded):
    from lorastudio import config, evaluate as ev
    ig = env.ig
    graphs = []

    def run_prompt(g, on_progress=None):
        graphs.append(g)
        out = config.DATA_DIR / "comfy_output"
        out.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(out / f"{len(graphs)}.png")
        return [{"filename": f"{len(graphs)}.png"}]
    for name, fn in {"ensure_started": lambda *a: None, "run_prompt": run_prompt, "log_size": lambda: 0,
                     "lora_warnings": lambda _n: [], "running": lambda: True}.items():
        monkeypatch.setattr(ev.comfy, name, fn)
    for k, v in {"ppm": True, "ref_anima": True, "ref_moss": True, **loaded}.items():
        monkeypatch.setattr(ev.comfy, k, v)
    monkeypatch.setattr(ig, "_arm_idle_stop", lambda: None)
    e = ig.submit(_form(model, ref=ref), env.runner)
    ig.run(e["id"])
    return ig.get_entry(e["id"]), graphs


def test_a_request_reaches_comfyui_with_the_adapter_and_the_pictures(env, monkeypatch):
    from lorastudio import evaluate as ev
    ad = _st(env.models / "snapref_moss" / "snapref_moss_v1_pre1.safetensors", MOSS_KEYS, MOSS_META)
    e, graphs = _run(env, monkeypatch, env.moss, _ref(env, 2))
    assert e["status"] == "done" and e["images"], e["message"]
    node = _one(graphs[0], "SnapRefMossAdvanced")[1]["inputs"]
    staged = ev.COMFY_MODELS / "snapref_moss" / node["adapter"]               # in the node's own folder, as ComfyUI is told
    assert staged.is_file() and staged.name == ad.name
    for n in (1, 2):
        assert (ev.COMFY_INPUT / graphs[0][node[f"image_{n}"][0]]["inputs"]["image"]).is_file()
    assert not any("参照画像" in w for w in e["warnings"])
    # Anima: the adapter goes where LoRAs go (the node takes it from there), the pictures on white
    v2s = _st(env.models / "loras" / "snapref_v2s_pre1.safetensors", ANIMA_KEYS, V2S)
    e, graphs = _run(env, monkeypatch, env.anima, _ref(env, mode="char"))
    node = _one(graphs[0], "AnimaRefPPM")[1]["inputs"]
    assert (ev.COMFY_MODELS / "loras" / node["lora_name"]).name == v2s.name and node["mode"] == "character"
    assert _one(graphs[0], "LoadImage")[1]["inputs"]["image"].endswith("_w.png")


def test_without_the_node_the_request_says_so_and_goes_on(env, monkeypatch):
    """The node pack could not be put in place (or failed to load on this ComfyUI): no node ComfyUI would refuse."""
    _st(env.models / "snapref_moss" / "snapref_moss_v1_pre1.safetensors", MOSS_KEYS, MOSS_META)
    e, graphs = _run(env, monkeypatch, env.moss, _ref(env), ref_moss=False)
    assert e["status"] == "done" and "SnapRefMossAdvanced" not in _types(graphs[0])
    assert any("SnapRef Moss" in w and "参照画像を使わずに" in w for w in e["warnings"])
    _st(env.models / "loras" / "snapref_v2a.safetensors", ANIMA_KEYS, V2A)
    e, graphs = _run(env, monkeypatch, env.anima, _ref(env), ref_anima=False)
    assert "AnimaRefPPM" not in _types(graphs[0]) and any("ComfyUI-ppm" in w for w in e["warnings"])


def test_an_adapter_removed_after_the_request_was_made_is_said(env, monkeypatch):
    ad = _st(env.models / "snapref_moss" / "snapref_moss_v1_pre1.safetensors", MOSS_KEYS, MOSS_META)
    from lorastudio import evaluate as ev
    monkeypatch.setattr(ev.comfy, "after_failure", lambda ex: None)
    e = env.ig.submit(_form(env.moss, ref=_ref(env)), env.runner)
    ad.unlink()
    env.ig.run(e["id"])
    e = env.ig.get_entry(e["id"])
    assert e["status"] == "failed" and "参照アダプター" in e["message"]


# ------------------------------------------------------------------ the page's requests
def test_the_page_can_send_show_and_keep_reference_pictures(env):
    from fastapi.testclient import TestClient
    from lorastudio import server
    _st(env.models / "loras" / "snapref_v2a.safetensors", ANIMA_KEYS, V2A)
    with TestClient(server.app) as c:
        j = c.post("/api/imagegen/ref", content=_png("RGBA", hole=True)).json()
        assert j["name"].startswith("ref_") and j["transparent"]
        assert c.get(f"/api/imagegen/ref/{j['name']}").status_code == 200
        assert c.get("/api/imagegen/ref/nothing.png").status_code == 404
        assert c.post("/api/imagegen/ref", content=b"not an image").status_code == 400
        form = _form(env.anima, ref={"images": [{"name": j["name"], "weight": 0.5}], "mode": "style", "strength": 1.5})
        r = c.put("/api/imagegen/form", json=form).json()
        assert r["ref"]["usable"] and r["ref"]["max"] == 8 and r["ref"]["modes"] == ["cs", "char"]
        assert r["ref"]["chosen"] is None and any("画風だけ" in x for x in r["check"])   # v2a has no style mode
        st = c.get("/api/imagegen").json()
        assert st["form"]["ref"] == {"images": [{"name": j["name"], "weight": 0.5}], "mode": "style", "strength": 1.5,
                                     "fidelity": 1.0, "adapter": ""}
        r = c.put("/api/imagegen/form", json=_form(env.sdxl, ref=form["ref"])).json()
        assert not r["ref"]["usable"]
        lib = c.get("/api/library").json()
        assert [Path(a["path"]).name for a in lib["ref_adapters"]] == ["snapref_v2a.safetensors"] and lib["loras"] == []


# ------------------------------------------------------------------ おすすめのモデル
def test_the_catalog_entry_fetches_files_and_adds_no_model(env, monkeypatch):
    from lorastudio import addons, models
    got = []

    def download(repo, path, dest, token, st, gb=None):
        got.append((repo, path))
        if path.endswith(".safetensors"):
            _st(dest, MOSS_KEYS, MOSS_META)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"onnx")
        return dest
    monkeypatch.setattr(addons, "_download", download)
    monkeypatch.setattr(addons, "_whole", lambda f, gb: f.is_file())          # the made-up files are tiny
    monkeypatch.setattr(addons, "_comfy_existing", lambda names, gb: None)
    engines = []
    monkeypatch.setattr(addons, "install_engine", lambda name, st=None: engines.append(name))
    monkeypatch.setattr(addons, "engine_ready", lambda name: True)
    monkeypatch.setattr(addons.shutil, "disk_usage", lambda p: SimpleNamespace(free=1e12))
    entry = models.catalog_entry("snapref_moss_pre1")
    assert entry["addon"] and {f[3] for f in entry["files"].values()} == {"snapref_moss"}
    view = {c["id"]: c for c in addons.catalog_view()}
    assert view["snapref_moss_pre1"]["installed_model"] is None and view["snapref_v2s_pre1"]["size_gb"] == 0.5
    before = [m["id"] for m in models.registry.list()]
    st = {"state": "running", "done_bytes": 0, "total_bytes": 1, "error": None, "message": ""}
    addons._work(entry, addons.resolve_files(entry), None, st)
    assert st["state"] == "done", st
    assert got == [("0ppxnhximxr/SnapRef-Moss-PRE1", "snapref_moss_v1_pre1.safetensors"), ("skytnt/anime-seg", "isnetis.onnx")]
    assert engines == ["SnapRef-Moss"]                                        # the node and the background-removal parts
    assert [m["id"] for m in models.registry.list()] == before                # not a model
    assert {c["id"]: c for c in addons.catalog_view()}["snapref_moss_pre1"]["installed_model"]
    assert [a["name"] for a in models.library.ref_adapters("moss_image")] == ["snapref_moss_v1_pre1"]
    from lorastudio import evaluate, snapref
    assert evaluate.Comfy._matting() == str(env.models / "snapref_moss" / "isnetis.onnx") and snapref.matting()["model"]
    assert models.library.misplaced() == []                                   # models/snapref_moss is a folder this tool reads


def test_the_adapter_is_not_downloaded_without_a_model_to_use_it_with(env, monkeypatch):
    from lorastudio import addons, config
    config.settings().set("models", [m for m in config.settings().get("models", []) if m.get("family") != "anima"])
    with pytest.raises(ValueError, match="先に Anima"):
        addons.start("snapref_v2s_pre1")
    monkeypatch.setattr(addons.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    assert addons.start("snapref_moss_pre1")["state"] == "running"            # a MOSS-Image model is there


# ------------------------------------------------------------------ the node packs, on a PC without git
def test_bundled_copies_are_the_pinned_commits():
    from lorastudio import addons, config
    lock = json.loads((config.ROOT / "engines.lock.json").read_text(encoding="utf-8"))["engines"]
    for name in (addons.PPM, addons.SNAPREF_MOSS):
        src = addons.bundled_dir(name)
        assert (src / addons.BUNDLE_MARK).read_text(encoding="utf-8").strip() == lock[name]["commit"], name
        assert (src / "LICENSE").is_file() and (src / "__init__.py").is_file()
    # the nodes the graphs name are in the bundled sources
    moss = (addons.bundled_dir(addons.SNAPREF_MOSS) / "nodes.py").read_text(encoding="utf-8")
    assert '"SnapRefMossAdvanced": SnapRefMossAdvanced' in moss
    ppm = addons.bundled_dir(addons.PPM) / "src" / "nodes_ppm" / "reference"
    assert 'node_id="AnimaRefPPM"' in (ppm / "anima_ref.py").read_text(encoding="utf-8")
    assert '"style"' in (ppm / "anima_ref.py").read_text(encoding="utf-8")   # the version that knows SnapRef v2s's style mode
    assert 'node_id="ReferenceCondPPM"' in (ppm / "ref_cond.py").read_text(encoding="utf-8")
    assert lock[addons.SNAPREF_MOSS]["path"].endswith("custom_nodes/snapref_moss") and lock[addons.SNAPREF_MOSS]["subdir"]


def test_the_moss_node_is_put_in_place_from_the_zip_without_git_or_network(tmp_path, monkeypatch):
    from lorastudio import addons, config, evaluate
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "COMFY_DIR", tmp_path / "engines" / "ComfyUI")
    lock = {"engines": {"SnapRef-Moss": {"url": "https://github.com/ArcAnima/SnapRef.git", "commit": "abc", "subdir": "comfyui_nodes/snapref_moss",
                                         "path": "engines/ComfyUI/custom_nodes/snapref_moss", "env": "comfy", "pip": ["onnxruntime==1"]}}}
    monkeypatch.setattr(addons, "_lockfile", lambda: lock)
    monkeypatch.setattr(addons, "_fetch_engine", lambda e, d: (_ for _ in ()).throw(AssertionError("no network")))
    monkeypatch.setattr(addons, "_run", lambda argv, cwd=None: (_ for _ in ()).throw(AssertionError("pip is not run when ComfyUI starts")))
    monkeypatch.setattr(addons, "_tried", set())
    monkeypatch.setenv("PATH", str(tmp_path))                                 # no git, no python to be found
    addons._ready.clear()
    src = tmp_path / "engines" / "bundled" / "SnapRef-Moss"
    (src / "core").mkdir(parents=True)
    (src / "__init__.py").write_text("", encoding="utf-8")
    (src / "core" / "runtime.py").write_text("", encoding="utf-8")
    (src / addons.BUNDLE_MARK).write_text("abc\n", encoding="utf-8")
    assert "snapref_moss" not in evaluate.Comfy._custom_nodes()
    assert addons.ensure_node(addons.SNAPREF_MOSS)
    d = tmp_path / "engines" / "ComfyUI" / "custom_nodes" / "snapref_moss"
    assert (d / "core" / "runtime.py").is_file() and "snapref_moss" in evaluate.Comfy._custom_nodes()
    addons._ready.clear()                                                     # as after a restart of the app: still ready,
    assert addons.engine_ready(addons.SNAPREF_MOSS)                           # read from the folder alone
    addons._ready.clear()


def test_one_folder_of_a_repository_is_taken_from_githubs_zip(tmp_path, monkeypatch):
    """Without the bundled copy (the lock moved on): only comfyui_nodes/snapref_moss of the zip, directly in the
    node's folder - the whole repository there would load the Anima node instead."""
    from lorastudio import enginefetch

    def download(url, dest, timeout=60):
        assert url == "https://github.com/ArcAnima/SnapRef/archive/abc.zip"
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr("SnapRef-abc/__init__.py", "ANIMA = 1")
            z.writestr("SnapRef-abc/assets/hero.jpg", "x" * 100)
            z.writestr("SnapRef-abc/comfyui_nodes/snapref/__init__.py", "")
            z.writestr("SnapRef-abc/comfyui_nodes/snapref_moss/__init__.py", "MARK = 1")
            z.writestr("SnapRef-abc/comfyui_nodes/snapref_moss/core/runtime.py", "")
            z.writestr("SnapRef-abc/comfyui_nodes/snapref_moss_extra/x.py", "")   # a folder whose name only begins the same
    monkeypatch.setattr(enginefetch, "_download", download)
    d = tmp_path / "custom_nodes" / "snapref_moss"
    enginefetch.fetch_archive("https://github.com/ArcAnima/SnapRef.git", "abc", d, log=lambda m: None, subdir="comfyui_nodes/snapref_moss")
    assert sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()) == sorted(
        [enginefetch.FILES, enginefetch.MARK, "__init__.py", "core/runtime.py"])
    assert (d / "__init__.py").read_text() == "MARK = 1" and enginefetch.head_commit(d) == "abc"


def test_comfyui_is_told_of_the_adapter_folder_and_the_matting_model(env, monkeypatch):
    from lorastudio import config, evaluate
    c = evaluate.Comfy()
    text = c._write_extra_paths().read_text(encoding="utf-8")
    assert "  snapref_moss: |" in text and str(evaluate.COMFY_MODELS / "snapref_moss") in text
    assert evaluate.Comfy._matting() is None
    f = config.MODELS_DIR / "snapref_moss" / "isnetis.onnx"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x")
    assert evaluate.Comfy._matting() == str(f)
    # the model arrived while ComfyUI runs: it is started again for the next request (its place is given at start)
    calls = []
    monkeypatch.setattr(c, "running", lambda: True)
    monkeypatch.setattr(c, "refresh", lambda: calls.append("refresh"))
    monkeypatch.setattr(c, "start", lambda: calls.append("start"))
    c.started_extra, c.started_nodes, c.started_attention, c.started_matting = {}, c._custom_nodes(), "", None
    c.ensure_started()
    c.started_matting = str(f)
    c.ensure_started()
    assert calls == ["refresh", "start"]
