"""Plain image generation ("画像生成"): model + LoRAs + prompt + size, nothing added by the tool.

Used to check a checkpoint / LoRA / prompt before using it for material generation; a result's settings
can be copied into a project's material-generation recipe.  The prompt is sent exactly as typed (no shot
words, no background removal): those are added only when the settings are used for LoRA material.

Requests run on the same serial GPU queue as training and evaluation.  ComfyUI is kept running for a
few minutes after a request so the next try does not reload the model; it is stopped as soon as any
other GPU job takes the GPU, or after the idle time.
"""
from __future__ import annotations

import copy
import json
import os
import random
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

from . import comfyflow, config, loraconf, snapref
from .evaluate import ATTENTION_FLAGS, ATTENTION_PACKAGES, EASYCACHE_MODES, apply_perf_sampling, attention_installed
from .evaluate import (COUPLE_FAMILIES, EDIT_H3, KEEP_COMFY_OWNERS, NATIVE_SIZE, SAMPLING, comfy, comfy_user, take_output,
                       wants_negpip)
from .events import bus
from .generate import (FAST_SLOTS, IMAGE_FAMILIES, _stage, build_graph, check_model_loras, check_seed, clamp_denoise,
                       default_sampling, source_file, stage_comfy_input, save_source_image, stage_model_files, tuned_note)
from .gpu import gpu
from .models import EDIT_CHINOLL, detect_lora, experimental_note, registry

LABEL = "画像生成"
OWNER = SimpleNamespace(id="__imagegen__")   # stands in for a project on the job queue
DIR = config.DATA_DIR / "imagegen"
IMG_DIR = DIR / "images"   # the default place; config.storage_dir("imagegen") is where new images go
MAX_COUNT = 100   # per request; images come one after another with consecutive seeds and can be stopped any time
HISTORY = DIR / "history.json"
FORM = DIR / "form.json"
PRESETS = DIR / "presets.json"
PRESET_THUMBS = DIR / "preset_thumbs"
PRESET_THUMB_PX = 512
INIT_DIR = DIR / "init"   # source images of image-to-image (one file per content, shared by the requests using it)
REF_DIR = DIR / "refs"    # reference pictures (参照画像, SnapRef), kept the same way
DENOISE_DEFAULT = 0.6
PRESET_KEYS = ("model_id", "loras", "positive", "negative")
KEEP_ALIVE_S = 300
BATCH_SIZES = (1, 2, 4)
SAMPLING_KEYS = ("steps", "cfg", "sampler", "scheduler", "clip_skip", "fast", "rescale", "easycache", "compile")   # not fast_choices (computed)

_lock = threading.RLock()
_cancel: set[str] = set()
_progress: dict[str, dict] = {}   # running request -> {phase, image, count, step, steps, eta_s} (memory only)
_kept = False          # ComfyUI is running only because of this page (stopped when someone else needs the GPU)
_idle_timer: threading.Timer | None = None


def img_file(name: str) -> Path:
    """A generated image: in the current place, else in a place used before (the images stay where they were
    made when the place is changed on the settings page)."""
    dirs = config.storage_dirs("imagegen")
    return next((d / name for d in dirs if (d / name).exists()), dirs[0] / name)


# history.json / presets.json / form.json are kept in memory and read again only when the file changed (its
# modification time and size): the history keeps every request, and it was read and parsed whole several times for
# each image made and each look at the page.
_files: dict[Path, tuple] = {}   # path -> ((mtime_ns, size), data)


def _sig(path: Path):
    try:
        st = path.stat()
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


_RETRY_S = 0.15   # wait before reading a file again that could not be read (longer each time)


def _read_text(path: Path, tries: int = 4) -> str | None:
    """The file's text, None when there is no such file.  A read that fails for a moment (antivirus or backup
    software holding the file) is retried; one that keeps failing raises, so nothing is saved over the file."""
    for i in range(tries):
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError:
            raise
        except OSError as e:
            if i == tries - 1:
                raise RuntimeError(f"{path.name} を読めませんでした（{e}）。ほかのソフト（ウイルス対策・バックアップなど）が"
                                   "このファイルを開いていないか確認してから、もう一度試してください。") from e
            time.sleep(_RETRY_S * (i + 1))
    return None


def _data(path: Path, default):
    """The file's content as kept in memory: the object itself, for use under _lock (callers hand out copies).
    No file: default.  A file that cannot be read is not taken for an empty one (the next save would replace the
    history / the saved settings with nothing): what was read before is used, else RuntimeError.  A broken file
    is moved aside (<name>.broken-<time>.json) before starting over."""
    with _lock:
        sig, hit = _sig(path), _files.get(path)
        if hit and sig is not None and hit[0] == sig:
            return hit[1]
        try:
            text = _read_text(path)
        except RuntimeError:
            if hit and sig is not None:   # still there, only not readable now: this app is its only writer
                return hit[1]
            raise
        except ValueError:
            text = ""   # not UTF-8: broken
        if text is None:
            _files.pop(path, None)
            return default
        try:
            data = json.loads(text)
            if not isinstance(data, type(default)):
                raise ValueError("unexpected content")
        except ValueError:
            broken = path.with_name(f"{path.stem}.broken-{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}")
            try:
                os.replace(path, broken)
            except OSError as e:
                raise RuntimeError(f"{path.name} が壊れていて、退避もできませんでした（{e}）。ほかのソフトが"
                                   "このファイルを開いていないか確認してから、もう一度試してください。") from e
            _files.pop(path, None)
            return default
        _files[path] = (sig, data)
        return data


def _save(path: Path, data):
    """Write the file (atomically) and keep `data` as its content in memory.  The caller gives `data` away."""
    with _lock:
        try:
            config.atomic_write_json(path, data)
        except BaseException:
            _files.pop(path, None)   # memory must not be ahead of the file
            raise
        _files[path] = (_sig(path), data)


def _load(path: Path, default):
    """A copy of the file's content the caller may change."""
    with _lock:
        return copy.deepcopy(_data(path, default))


def _entry_copy(e: dict) -> dict:
    """A history entry the caller may change (its own keys, settings, images, warnings) without touching the one
    kept in memory.  Not a deep copy: the history can hold thousands of entries."""
    out = dict(e)
    if isinstance(out.get("settings"), dict):
        out["settings"] = dict(out["settings"])
    for k in ("images", "warnings"):
        if isinstance(out.get(k), list):
            out[k] = list(out[k])
    return out


def history() -> list[dict]:
    with _lock:
        return [_entry_copy(e) for e in _data(HISTORY, [])]


def get_entry(eid: str) -> dict | None:
    """One request of the history (a copy), None when it is not there."""
    with _lock:
        e = next((x for x in _data(HISTORY, []) if x["id"] == eid), None)
        return _entry_copy(e) if e else None


def _save_history(items: list[dict]):
    _save(HISTORY, items)


def _add_entry(e: dict):
    with _lock:
        items = _data(HISTORY, [])
        items.insert(0, copy.deepcopy(e))   # the caller keeps (and returns) its own
        _save_history(items)


def _update(eid: str, **fields):
    with _lock:
        items = _data(HISTORY, [])
        for e in items:
            if e["id"] == eid:
                e.update(copy.deepcopy(fields))   # e.g. the list of images the running request goes on filling
                break
        _save_history(items)
    bus.publish("imagegen", id=eid, **{k: v for k, v in fields.items() if k in ("status", "message")})


def _set_progress(eid: str, **fields):
    p = _progress.setdefault(eid, {})
    p.update(fields)
    bus.publish("imagegen", id=eid, progress=dict(p))


def progress(eid: str) -> dict | None:
    return _progress.get(eid)


def get_form() -> dict:
    return _load(FORM, {})


def save_form(form: dict):
    _save(FORM, copy.deepcopy(form))


def presets() -> list[dict]:
    """Saved combinations of model, LoRAs and prompt (「保存した設定」), in the order they were saved."""
    with _lock:
        return _load(PRESETS, [])


def _write_presets(items: list[dict]):
    _save(PRESETS, copy.deepcopy(items))   # callers go on using (and returning) the presets in the list


def _update_preset(pid: str, **fields) -> bool:
    with _lock:
        items = presets()
        p = next((x for x in items if x["id"] == pid), None)
        if p:
            p.update(fields)
            _write_presets(items)
    if p:
        bus.publish("imagegen", preset=pid)
    return bool(p)


def save_preset(body: dict, runner=None) -> dict:
    """Save the model / LoRAs / prompt under a name.  A preset with the same name is replaced in place (its
    creation date and picture stay until the new picture is made).  With a runner, one image of the preset
    is queued as its thumbnail, at the size / detailed settings / seed in body["thumb"].
    body["restore"] (「元に戻す」 after a deletion) puts the deleted preset back as it was, at body["index"]."""
    name = (body.get("name") or "").strip()
    if not name:
        raise ValueError("名前を入れてください")
    if len(name) > 80:
        raise ValueError("名前は 80 文字以内にしてください")
    now = time.time()
    preset = {"id": body.get("id") or uuid.uuid4().hex[:12], "name": name, "created": now, "saved": now,
              **{k: body.get(k) for k in PRESET_KEYS}}
    if body.get("restore"):
        preset.update({k: body[k] for k in ("created", "saved", "thumb_file", "thumb", "model_name") if k in body})
    preset["loras"] = [{"path": lo["path"], "strength": float(lo["strength"] if lo.get("strength") is not None else 1.0),
                        **({"trigger": bool(lo["trigger"])} if lo.get("trigger") is not None else {}),
                        **({"words": loraconf.clean_words(lo["words"])} if isinstance(lo.get("words"), list) else {})}
                       for lo in preset["loras"] or [] if lo.get("path")]
    model = registry.get(preset.get("model_id") or "")
    if model:
        preset["model_name"] = model["name"]
    preset.setdefault("model_name", "")
    with _lock:
        items = presets()
        same = next((i for i, x in enumerate(items) if x["name"] == name), None)
        if same is None:
            at = body.get("index")
            items.insert(at if isinstance(at, int) and 0 <= at <= len(items) else len(items), preset)
        else:
            old = items[same]
            preset.update(id=old["id"], created=old.get("created", old.get("saved", now)))
            for k in ("thumb_file", "thumb"):
                if k in old and k not in preset:
                    preset[k] = old[k]
            items[same] = preset
        _write_presets(items)
    if runner is not None and not body.get("restore"):
        preset["thumb"] = make_preset_thumb(preset["id"], body.get("thumb") or {}, runner)
    return preset


def make_preset_thumb(pid: str, opts: dict, runner) -> dict:
    """Queue one image of the preset as its thumbnail.  opts: width / height / sampling / seed (the form's
    values when it was saved).  Returns the thumbnail state stored on the preset."""
    p = next((x for x in presets() if x["id"] == pid), None)
    if not p:
        raise ValueError("その設定は見つかりません")
    form = {**{k: p.get(k) for k in PRESET_KEYS}, **{k: opts.get(k) for k in ("width", "height", "sampling", "seed")},
            "count": 1, "thumb_for": pid, "thumb_name": p["name"]}
    try:
        e = submit(form, runner)
        state = {"status": "queued", "entry": e["id"]}
    except ValueError as ex:   # e.g. the model file is gone: the preset is saved, only without a picture
        state = {"status": "failed", "message": f"サムネイルを作れませんでした: {ex}"}
    _update_preset(pid, thumb=state)
    return state


def _preset_thumb_done(pid: str, eid: str, image: Path | None, message: str):
    """Called when a thumbnail request ends.  Only the newest request of the preset may set its picture."""
    p = next((x for x in presets() if x["id"] == pid), None)
    if not p or (p.get("thumb") or {}).get("entry") != eid:
        return
    if image is None:
        if p["thumb"].get("status") != "queued":   # e.g. recover() seeing a request that already set the picture
            return
        _update_preset(pid, thumb={"status": "failed", "entry": eid, "message": message})
        return
    try:
        from PIL import Image
        PRESET_THUMBS.mkdir(parents=True, exist_ok=True)
        name = f"{pid}_{eid}.webp"
        with Image.open(image) as x:
            x = x.convert("RGB")
            x.thumbnail((PRESET_THUMB_PX, PRESET_THUMB_PX))
            tmp = PRESET_THUMBS / f"{name}.{uuid.uuid4().hex[:8]}.tmp"
            x.save(tmp, "WEBP", quality=88)
            tmp.replace(PRESET_THUMBS / name)
    except Exception as ex:
        _update_preset(pid, thumb={"status": "failed", "entry": eid, "message": f"サムネイルを保存できませんでした: {ex}"})
        return
    _update_preset(pid, thumb_file=name, thumb={"status": "done", "entry": eid})
    prune_preset_thumbs()


def prune_preset_thumbs(min_age_s: float = 600):
    """Remove picture files no preset points to (replaced ones, and those of deleted presets once 「元に戻す」
    is long past)."""
    if not PRESET_THUMBS.is_dir():
        return
    keep = {p.get("thumb_file") for p in presets()}
    for f in PRESET_THUMBS.glob("*.webp"):
        try:
            if f.name not in keep and time.time() - f.stat().st_mtime > min_age_s:
                f.unlink()
        except OSError:
            pass


def delete_preset(pid: str) -> dict | None:
    """Remove a preset; returns it (so the page can offer 「元に戻す」), or None when there was none."""
    with _lock:
        items = presets()
        at = next((i for i, x in enumerate(items) if x["id"] == pid), None)
        if at is None:
            return None
        gone = dict(items.pop(at), index=at)
        _write_presets(items)
    return gone


def native_size(model: dict | None) -> int:
    return NATIVE_SIZE.get((model or {}).get("family"), 1024)


# MiniMax H3-Image: sides in multiples of 32 (the conditioning node's step), up to the longest side of the model
# card's 16 MP sizes (21:9, 6272 x 2688)
SIZE_LIMITS = {"h3_image": (32, 6272)}
# ... and the area of those sizes (6272 x 2688 = 16.9 MP): both sides at the longest would be 39 MP
AREA_LIMITS = {"h3_image": 6272 * 2688}


def size_limits(model: dict | None) -> dict:
    step, top = SIZE_LIMITS.get((model or {}).get("family"), (16, 2048))
    return {"step": step, "min": 512, "max": top}


def _size(v, default: int, model: dict | None = None) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return default
    lim = size_limits(model)
    return max(lim["min"], min(lim["max"], round(n / lim["step"]) * lim["step"]))


def fit_area(w: int, h: int, model: dict | None) -> tuple[int, int]:
    """The size made smaller with its proportions kept when its area is over the model's limit (sides stay multiples
    of the model's step, rounded down)."""
    top = AREA_LIMITS.get((model or {}).get("family"))
    if not top or w * h <= top:
        return w, h
    lim = size_limits(model)
    k = (top / (w * h)) ** 0.5
    return (max(lim["min"], int(w * k) // lim["step"] * lim["step"]),
            max(lim["min"], int(h * k) // lim["step"] * lim["step"]))


def save_init(data: bytes) -> dict:
    return save_source_image(data, INIT_DIR)


def init_file(name) -> Path | None:
    return source_file(INIT_DIR, name)


def _denoise(v) -> float:
    return clamp_denoise(v, DENOISE_DEFAULT)


def save_ref(data: bytes) -> dict:
    return snapref.save_image(data, REF_DIR)


def ref_file(name) -> Path | None:
    return snapref.image_file(REF_DIR, name)


def ref_view(form: dict, model: dict | None) -> dict:
    """What the page shows under 参照画像 for the chosen model: whether the model can take reference pictures, how
    many, the adapters there are (with the modes each knows) and the one a request would use now."""
    fam = (model or {}).get("family")
    if fam not in snapref.FAMILIES:
        return {"family": fam, "usable": False, "max": 0, "adapters": [], "chosen": None, "modes": []}
    found = snapref.adapters(fam)
    ref = snapref.clean(form.get("ref")) or {"mode": "cs", "adapter": ""}
    a = snapref.pick(fam, ref["mode"], ref["adapter"], found)
    return {"family": fam, "usable": True, "max": snapref.MAX_IMAGES[fam],
            "adapters": [{"path": x["path"], "name": x["name"], "modes": x["modes"]} for x in found],
            "chosen": a["path"] if a else None,
            # the modes any adapter there knows (SnapRef Moss: one); none there: all, so the choice is not lost
            "modes": (sorted({m for x in found for m in x["modes"]}, key=snapref.REF_MODES.index) if found else list(snapref.REF_MODES))
            if fam == "anima" else ["cs"],
            "catalog": snapref.CATALOG_NAME[fam]}


# MOSS-Image editing (an edit LoRA and a source image): ComfyUI-Moss-Image-Edit-Native's recommended settings, 30 steps
# euler / simple, cfg 5 for chinoll's LoRA and 3 for MOSS-Image-Edit-HQ; what the user set in 詳細 is kept
EDIT_SAMPLING = {"steps": 30, "sampler": "euler", "scheduler": "simple"}


def edit_format(model: dict | None, form: dict) -> str | None:
    """The edit layout when the request edits its source image: MOSS-Image, a source image and an edit LoRA among the LoRAs;
    MiniMax H3-Image with a source image (the model edits it itself: EDIT_H3)."""
    if model and model["family"] == "h3_image" and form.get("init_image"):
        return EDIT_H3
    if not model or model["family"] != "moss_image" or not form.get("init_image"):
        return None
    for lo in form.get("loras") or []:
        try:
            fmt = lo.get("path") and detect_lora(Path(lo["path"])).get("edit_format")
        except (OSError, ValueError):
            fmt = None
        if fmt:
            return fmt
    return None


def request_sampling(model: dict | None, form: dict) -> tuple[dict, str | None]:
    """The default sampling of a request and its edit layout (None: not editing)."""
    edit = edit_format(model, form)
    fast = (form.get("sampling") or {}).get("fast") or None
    # reference pictures on MOSS-Image (SnapRef Moss): its own sampling, as for editing below
    ref = not edit and bool(model) and model["family"] == "moss_image" and bool(snapref.settings(snapref.clean(form.get("ref")), model))
    # editing / reference pictures: the 8-step LoRA (made for text-to-image) only when switched on in 詳細
    ds = default_sampling(model, fast or ("off" if edit or ref else None))
    if edit == EDIT_H3:   # the model's own 6 steps, as for text-to-image
        return ds, edit
    if edit and ds.get("fast") in (None, "off"):
        ds.update(EDIT_SAMPLING, cfg=5.0 if edit == EDIT_CHINOLL else 3.0)
    if ref and ds.get("fast") in (None, "off"):
        ds.update(snapref.MOSS_SAMPLING)
    return ds, edit


ATTENTION_LABEL = {"pytorch": "PyTorch（SDPA）", "split": "Split", "quad": "Sub-quadratic", "sage": "SageAttention",
                   "flash": "FlashAttention"}


def companions(form: dict, model: dict | None) -> dict:
    """The VAE / text encoder (CLIP) chosen in 詳細 instead of the model's own: {"vae": path, "te": path}.
    SDXL checkpoints carry two text encoders (CLIP-L and -G), which one file cannot replace: only the VAE there."""
    out = {}
    for kind in ("vae", "te"):
        p = str(form.get(kind) or "").strip()
        if p and not (kind == "te" and (model or {}).get("family") == "sdxl"):
            out[kind] = p
    return out


def check_extras(form: dict, model: dict | None) -> list[str]:
    from .models import library
    errors = []
    for kind, p in companions(form, model).items():
        what = "VAE" if kind == "vae" else "CLIP（テキストエンコーダー）"
        if not Path(p).is_file():
            errors.append(f"詳細設定で選んだ {what} のファイルが見つかりません: {Path(p).name}")
        elif model and library.fits(model["family"], kind, p) is False:
            errors.append(f"詳細設定で選んだ {what}（{Path(p).name}）は、このモデル用ではありません。")
    att = form.get("attention") or ""
    if att and att not in ATTENTION_FLAGS:
        errors.append("アテンションの種類が正しくありません。")
    elif att in ATTENTION_PACKAGES and not attention_installed()[att]:
        errors.append(f"{ATTENTION_LABEL[att]} は ComfyUI の環境に入っていないため使えません。詳細設定のアテンションを「標準」にしてください。")
    # torch.compile asked for by this request (the global setting is checked in set_comfy_perf / effective_perf):
    # without Triton, ComfyUI fails in the middle of sampling
    smp = form.get("sampling") if isinstance(form.get("sampling"), dict) else {}
    if smp.get("compile") == "on" and not attention_installed().get("triton"):
        errors.append("torch.compile を使うには Triton が要りますが、ComfyUI の環境に入っていません。"
                      "設定の「生成の高速化」から導入するか、詳細設定の torch.compile を「使わない」にしてください。")
    return errors


def check(form: dict) -> dict:
    if form.get("workflow"):   # workflow のまま生成: its own model / LoRAs / size / sampling
        errors = [] if comfyflow.meta(form["workflow"]) else ["読み込んだ workflow が見つかりません。画像をもう一度読み込んでください。"]
        errors += check_extras({"attention": form.get("attention")}, None)
        return {"errors": errors, "notes": [], "model": None}
    errors, model = check_model_loras(form.get("model_id"), form.get("loras"), IMAGE_FAMILIES)
    errors += check_extras(form, model)
    if not (form.get("positive") or "").strip():
        errors.append("プロンプトを入力してください。")
    if form.get("init_image") and not init_file(form["init_image"]):
        errors.append("元画像が見つかりません。もう一度選んでください。")
    notes = [experimental_note(model.get("variant"))] if model and experimental_note(model.get("variant")) else []
    if tuned_note(model):
        notes.append(tuned_note(model))
    reg = form.get("regions") if isinstance(form.get("regions"), dict) else {}
    ref_errors, ref_notes = snapref.check(snapref.clean(form.get("ref")), model, REF_DIR,
                                          edit=bool(edit_format(model, form)) and (model or {}).get("family") == "moss_image",
                                          regions=any(str(reg.get(k) or "").strip() for k in ("left", "right")))
    return {"errors": errors + ref_errors, "notes": notes + ref_notes, "model": model}


def submit(form: dict, runner) -> dict:
    """Queue one request (1-MAX_COUNT images with consecutive seeds) on the job runner.  Returns the history entry."""
    chk = check(form)
    if chk["errors"]:
        raise ValueError(" ".join(chk["errors"]))
    if form.get("workflow"):
        return _submit_workflow(form, runner)
    model = chk["model"]
    over = {k: v for k, v in (form.get("sampling") or {}).items() if k in SAMPLING_KEYS and v not in (None, "")}
    ds, edit = request_sampling(model, form)
    n = native_size(model)
    seed = form.get("seed")
    try:
        count = max(1, min(MAX_COUNT, int(form.get("count") or 1)))
    except (TypeError, ValueError):
        raise ValueError("枚数は整数で入れてください") from None
    try:
        batch_size = int(form.get("batch_size") or 1)
    except (TypeError, ValueError):
        batch_size = 1
    if batch_size not in BATCH_SIZES:
        batch_size = 1
    loras = [{"path": lo["path"], "strength": float(lo.get("strength", 1.0)),
              **({"trigger": bool(lo["trigger"])} if lo.get("trigger") is not None else {}),
              **({"words": loraconf.clean_words(lo["words"])} if isinstance(lo.get("words"), list) else {})}
             for lo in form.get("loras") or [] if lo.get("path")]
    # 左右で描き分ける (ComfyUI-ppm Attention Couple, SDXL / Anima): [left, right] as typed
    reg = form.get("regions") or {}
    regions = [str(reg.get("left") or "").strip(), str(reg.get("right") or "").strip()]         if model["family"] in COUPLE_FAMILIES and isinstance(reg, dict) else []
    regions = regions if any(regions) else []
    ref = snapref.settings(snapref.clean(form.get("ref")), model)   # 参照画像 (SnapRef): the pictures and the adapter file
    if ref and model["family"] == "anima":
        regions = []   # not together with the reference node (said on the page: snapref.check)
    # the typed prompt is kept as typed (restored by "この設定に戻す"); trigger words are added when sent
    sent, added = loraconf.apply(form["positive"].strip(), loras)
    asked = (_size(form.get("width"), n, model), _size(form.get("height"), n, model))
    width, height = fit_area(*asked, model)
    settings = {
        "model_id": model["id"], "model_name": model["name"], "family": model["family"],
        "loras": loras,
        "positive": form["positive"].strip(), "prompt_sent": sent, "trigger_words": added,
        "negative": (form.get("negative") or "").strip(),
        "width": width, "height": height,
        **({"size_asked": list(asked)} if (width, height) != asked else {}),   # made smaller (fit_area): said on the result
        "seed": check_seed(seed, count) if seed not in (None, "") else random.randint(1, 2**31 - 1000),
        "count": count,
        **({"batch_size": batch_size} if batch_size > 1 else {}),
        "sampling": {**ds, **over}, "sampling_overrides": over,
        **({"init_image": Path(form["init_image"]).name, "denoise": _denoise(form.get("denoise"))} if form.get("init_image") else {}),
        **({"edit": edit} if edit else {}),
        **({"thumb_for": form["thumb_for"], "thumb_name": form.get("thumb_name") or ""} if form.get("thumb_for") else {}),
        **({"regions": regions} if regions else {}),
        **({"ref": ref} if ref else {}),
        **companions(form, model),
        **({"attention": form["attention"]} if form.get("attention") in ATTENTION_FLAGS else {}),
    }
    entry = {"id": uuid.uuid4().hex[:12], "created": time.time(), "status": "queued", "message": "順番待ち",
             "settings": settings, "images": [], "warnings": []}
    _add_entry(entry)
    job = runner.enqueue_task(OWNER, LABEL, lambda: run(entry["id"]), on_cancel=lambda: cancel(entry["id"]))
    job.detail = (form.get("positive") or "").strip()[:60] or None
    job.entry = entry["id"]
    bus.publish("imagegen", id=entry["id"], status="queued", message="順番待ち")
    return entry


def _count(form: dict) -> int:
    try:
        return max(1, min(MAX_COUNT, int(form.get("count") or 1)))
    except (TypeError, ValueError):
        raise ValueError("枚数は整数で入れてください") from None


def _queue(entry: dict, runner, detail: str) -> dict:
    _add_entry(entry)
    job = runner.enqueue_task(OWNER, LABEL, lambda: run(entry["id"]), on_cancel=lambda: cancel(entry["id"]))
    job.detail = detail[:60] or None
    job.entry = entry["id"]
    bus.publish("imagegen", id=entry["id"], status="queued", message="順番待ち")
    return entry


def _wf_size(graph: dict, form: dict) -> dict:
    """The page's size (multiples of 16, as the form), or the workflow's own when the page has none."""
    own = comfyflow.latent_size(graph) or (None, None)
    if form.get("width") and form.get("height"):
        return {"width": _size(form["width"], own[0] or 1024), "height": _size(form["height"], own[1] or 1024)}
    return {"width": own[0], "height": own[1]}


def _submit_workflow(form: dict, runner) -> dict:
    """workflow のまま生成: the stored workflow with the page's prompt / negative (checked here, so a prompt that
    cannot go in is said before queueing), seed and count."""
    wid = form["workflow"]
    graph, m = comfyflow.load(wid), comfyflow.meta(wid)
    positive, negative = (form.get("positive") or "").strip(), (form.get("negative") or "").strip()
    comfyflow.apply_prompts(graph, positive, negative)   # ValueError: said on the page
    count = _count(form)
    seed = form.get("seed")
    seed = check_seed(seed, count) if seed not in (None, "") else random.randint(1, 2**31 - 1000)
    settings = {"workflow": wid, "workflow_source": m["source"], "workflow_summary": m["summary"],
                "model_name": "workflow", "family": None, "model_id": None, "loras": [],
                "positive": positive, "prompt_sent": positive, "trigger_words": [], "negative": negative,
                **_wf_size(graph, form), "seed": seed, "count": count, "sampling": {}, "sampling_overrides": {},
                **({"attention": form["attention"]} if form.get("attention") in ATTENTION_FLAGS else {})}
    entry = {"id": uuid.uuid4().hex[:12], "created": time.time(), "status": "queued", "message": "順番待ち",
             "settings": settings, "images": [], "warnings": []}
    return _queue(entry, runner, positive)


def cancel(eid: str) -> bool:
    e = get_entry(eid)
    if not e or e["status"] not in ("queued", "running"):
        return False
    _cancel.add(eid)
    if e["status"] == "queued":
        _update(eid, status="cancelled", message="中止しました")
        if e["settings"].get("thumb_for"):
            _preset_thumb_done(e["settings"]["thumb_for"], eid, None, "サムネイルの生成を中止しました")
    else:
        comfy.cancel_current()
    return True


def delete(eid: str) -> bool:
    with _lock:
        items = _data(HISTORY, [])
        e = next((x for x in items if x["id"] == eid), None)
        if not e or e["status"] in ("queued", "running"):
            return False
        for im in e["images"]:
            f = img_file(im["file"])
            for f in (f, f.parent / "thumbs" / (f.stem + ".webp")):
                try:
                    f.unlink()
                except OSError:
                    pass
        rest = [x for x in items if x["id"] != eid]
        _save_history(rest)
        init = e["settings"].get("init_image")
        if init and init != get_form().get("init_image") and not any(x["settings"].get("init_image") == init for x in rest):
            from .evaluate import COMFY_INPUT
            for f in (INIT_DIR / init, COMFY_INPUT / init):   # no other request or the form uses it
                f.unlink(missing_ok=True)
        _drop_refs(_ref_names(e["settings"]), rest)
    return True


def _ref_names(holder: dict) -> set[str]:
    """The reference pictures a form or a request's settings name."""
    ref = (holder or {}).get("ref")
    return {str(im.get("name")) for im in (ref.get("images") or []) if isinstance(im, dict) and im.get("name")} if isinstance(ref, dict) else set()


def _drop_refs(names: set[str], rest: list[dict]):
    """Remove the reference pictures no other request and not the form uses any more (also their copies in ComfyUI's
    input folder)."""
    if not names:
        return
    from .evaluate import COMFY_INPUT
    used = _ref_names(get_form()).union(*(_ref_names(x["settings"]) for x in rest))
    for name in names - used:
        f = ref_file(name)
        if f:
            f.unlink(missing_ok=True)
            for n in snapref.staged_names(name):
                (COMFY_INPUT / n).unlink(missing_ok=True)


def prune_refs(min_age_s: float = 600):
    """Remove the stored reference pictures neither the form nor any request names (put in and taken out again
    without generating).  Only this page's own copies (REF_DIR); a picture just sent is not in the saved form yet,
    so the newest ones are left."""
    if not REF_DIR.is_dir():
        return
    used = _ref_names(get_form()).union(*(_ref_names(x["settings"]) for x in history()))
    for f in REF_DIR.glob(snapref.PREFIX + "*.png"):
        try:
            if f.name not in used and time.time() - f.stat().st_mtime > min_age_s:
                f.unlink()
        except OSError:
            pass


def run(eid: str):
    """Generate one request.  Called from the serial GPU queue (the GPU is already ours)."""
    global _kept
    e = get_entry(eid)
    if not e or e["status"] != "queued" or eid in _cancel:
        _cancel.discard(eid)
        return
    s = e["settings"]
    if s.get("workflow"):
        return _run_workflow(eid, s)
    model = registry.get(s["model_id"])
    if not model or model["missing"]:
        _update(eid, status="failed", message="生成モデルのファイルが見つかりません")
        if s.get("thumb_for"):
            _preset_thumb_done(s["thumb_for"], eid, None, "生成モデルのファイルが見つかりません")
        return
    _update(eid, status="running", message="準備中（モデルを読み込んでいます）")
    _set_progress(eid, phase="loading", image=0, count=s["count"], step=0, steps=0, eta_s=None)
    img_dir = config.storage_dir("imagegen")
    img_dir.mkdir(parents=True, exist_ok=True)
    images, warnings = [], []
    durations: list[float] = []   # seconds per finished image, for the remaining-time estimate
    try:
        staged = stage_model_files(model)
        sampling = s["sampling"]
        fast_gone = sampling.get("fast") in FAST_SLOTS and FAST_SLOTS[sampling["fast"]] not in staged
        if fast_gone:   # the fast LoRA was removed after this request was made: its few steps / CFG 1 need it
            sampling = {**sampling, **SAMPLING.get(model["family"], {}), "fast": "off"}
        sampling = apply_perf_sampling(sampling, for_job="imagegen")
        loras = [(_stage("loras", lo["path"]), lo["strength"]) for lo in s["loras"]]
        if s.get("vae"):   # the VAE / CLIP chosen in 詳細 instead of the model's own
            staged["vae_override" if model["family"] == "sdxl" else "vae"] = _stage("vae", s["vae"])
        if s.get("te") and model["family"] != "sdxl":
            staged["te"] = _stage("text_encoders", s["te"])
        init = None
        if s.get("init_image"):
            src = init_file(s["init_image"])
            if not src:
                raise RuntimeError("元画像が見つかりません（消された可能性があります）")
            init = {"image": stage_comfy_input(src), "denoise": s["denoise"]}
        ref = None
        if s.get("ref"):   # 参照画像: the adapter file and the pictures, as ComfyUI finds them
            r, fam = s["ref"], model["family"]
            if not Path(r["adapter"]).is_file():
                raise RuntimeError(f"参照アダプターが見つかりません（消された可能性があります）: {Path(r['adapter']).name}")
            images = []
            for im in r["images"]:
                src = ref_file(im["name"])
                if not src:
                    raise RuntimeError("参照画像が見つかりません（消された可能性があります）")
                images.append({"image": snapref.stage_image(src, fam), "weight": im["weight"]})
            ref = {"adapter": _stage("snapref_moss" if fam == "moss_image" else "loras", r["adapter"]), "images": images,
                   "mode": r["mode"], "strength": r["strength"], "fidelity": r["fidelity"]}
        comfy._next_job = "imagegen"
        comfy.ensure_started(s.get("attention") or "")   # restarts only for unknown folders / custom nodes, or another attention / --fast
        _kept = True
        log0 = comfy.log_size()
        h3 = model["family"] == "h3_image"   # edits a source image itself (ComfyUI's own node): no edit pack needed
        if init and s.get("edit") and (h3 or comfy.moss_edit):   # MOSS-Image edit LoRA: the source image edited as the prompt says
            init["edit"] = s["edit"]
        # what needs ComfyUI-ppm / ComfyUI-Moss-Image-Edit-Native is left out when it could not be fetched or loaded: said on the result
        no_ppm = [] if comfy.ppm or not (s.get("regions") or s["sampling"].get("rescale") == "on"
                                          or (not s.get("edit") and wants_negpip(model["family"], s["positive"], s["negative"]))) else \
            ["追加の部品（ComfyUI-ppm）を読み込めなかったため、左右の描き分け・白飛びの抑制・マイナスの強さの指定なしで生成しました。"]
        if fast_gone:
            no_ppm.append("高速化の LoRA が見つからなかったため、通常の手数で生成しました。")
        if ref and not (comfy.ref_moss if model["family"] == "moss_image" else comfy.ref_anima):
            # the node pack was not put in place or did not load (ComfyUI's log says why): generated without it, and said
            no_ppm.append("参照画像を読む部品（" + ("SnapRef Moss" if model["family"] == "moss_image" else "ComfyUI-ppm") +
                          "）を読み込めなかったため、参照画像を使わずに生成しました。")
            ref = None
        if ref and init and s.get("edit") and not h3:   # (refused when the request is made; an older request)
            ref = None
        if init and s.get("edit") and not h3 and not comfy.moss_edit:
            no_ppm.append("編集用の部品（ComfyUI-Moss-Image-Edit-Native）を読み込めなかったため、指示での編集ではなく、"
                          "元画像を下地にする方法で生成しました。")
        if h3 and s["sampling"].get("rescale") == "on":
            no_ppm.append("MiniMax H3-Image では白飛びの抑制を使えないため、使わずに生成しました。")
        if h3 and s["negative"]:
            no_ppm.append("MiniMax H3-Image はネガティブプロンプトを使わないモデルのため、ネガティブプロンプトは使わずに生成しました。")
        if s.get("size_asked") and model["family"] in AREA_LIMITS:
            no_ppm.append(f"指定した画像サイズ {s['size_asked'][0]} × {s['size_asked'][1]} は、{model['name']} で作れる大きさ"
                          f"（縦 × 横で約 {AREA_LIMITS[model['family']] // 10000:,} 万画素まで）を超えているため、"
                          f"縦横比を保って {s['width']} × {s['height']} に縮めて生成しました。")
        if no_ppm:
            _update(eid, warnings=no_ppm)
        req_batch = max(1, min(4, int(s.get("batch_size") or 1)))
        eff_batch = req_batch if (req_batch > 1 and not init and not h3 and not ref and not s.get("regions")) else 1
        prompt_text = s.get("prompt_sent") or s["positive"]
        pipeline = comfy.running() and "run_prompt" not in comfy.__dict__
        queued_pid: str | None = None
        i = 0
        try:
            while i < s["count"]:
                if eid in _cancel:
                    break
                chunk = min(eff_batch, s["count"] - i)
                if i == 0:   # the count of images done is in the progress (memory only): the history file is written once per batch
                    _update(eid, message="生成中")
                t_img = time.time()
                first: list = []   # (time, step) of the first step report of this batch
                _set_progress(eid, phase="loading" if i == 0 else "sampling", image=i + 1, step=0, steps=0,
                              eta_s=_eta(durations, s["count"] - i - chunk, None))

                def on_progress(step, steps, i=i, chunk=chunk, t_img=t_img, first=first):
                    now = time.time()
                    if not first:
                        first.append((now, step))
                    t0, s0 = first[0]
                    rate = (now - t0) / (step - s0) if step > s0 else None   # measured seconds per step
                    this = (steps - step) * rate if rate else None
                    per = (steps * rate / chunk) if rate else None
                    _set_progress(eid, phase="sampling", image=i + 1, step=step, steps=steps,
                                  eta_s=_eta(durations, s["count"] - i - chunk, this, per))
                seed = s["seed"] + i
                g = build_graph(model, staged, loras, prompt_text, s["negative"], seed, s["width"], s["height"],
                                sampling, f"lsimg_{eid}", init=init, regions=s.get("regions"), ref=ref, batch_size=chunk)
                try:
                    if queued_pid is not None:
                        pid, queued_pid = queued_pid, None
                        out = comfy.wait_prompt(pid, on_progress=on_progress)
                    else:
                        out = comfy.run_prompt(g, on_progress=on_progress)
                except RuntimeError:
                    if eid in _cancel:
                        break
                    raise
                next_i = i + chunk
                # Overlap the next batch's GPU sampling with saving the finished images and updating history.json
                if pipeline and next_i < s["count"] and eid not in _cancel:
                    next_chunk = min(eff_batch, s["count"] - next_i)
                    g_next = build_graph(model, staged, loras, prompt_text, s["negative"], s["seed"] + next_i,
                                         s["width"], s["height"], sampling, f"lsimg_{eid}",
                                         init=init, regions=s.get("regions"), ref=ref, batch_size=next_chunk)
                    try:
                        queued_pid = comfy.queue_prompt(g_next)
                    except Exception:
                        queued_pid = None
                for k, o in enumerate(out[:chunk]):
                    name = f"{eid}_{i + k}_s{seed}.png"
                    take_output(o, img_dir / name)
                    images.append({"file": name, "seed": seed, **({"batch_index": k} if chunk > 1 else {})})
                elapsed = time.time() - t_img
                n_got = max(1, min(len(out), chunk))
                durations.extend([elapsed / n_got] * n_got)
                if i == 0 and loras:
                    warnings = comfy.lora_warnings(log0)
                _update(eid, images=images, warnings=no_ppm + ([f"LoRA の一部を読み込めませんでした（{len(warnings)} 件）。この生成モデルに合わない LoRA の可能性があります。"] if warnings else []))
                i = next_i
        finally:
            comfy.discard_prompt(queued_pid)
    except Exception as ex:
        _progress.pop(eid, None)
        _update(eid, status="failed", message=f"生成に失敗しました: {ex}", images=images)
        _kept = False
        comfy.after_failure(ex)
        _cancel.discard(eid)
        if s.get("thumb_for"):
            _preset_thumb_done(s["thumb_for"], eid, None, f"サムネイルの生成に失敗しました: {ex}")
        return
    _progress.pop(eid, None)
    if eid in _cancel:
        _cancel.discard(eid)
        _update(eid, status="cancelled", message=f"中止しました（{len(images)} 枚は残っています）", images=images)
    else:
        _update(eid, status="done", message="完了", images=images)
    if images:   # the model worked on this PC (検証済み in the model lists)
        registry.mark_checked(s.get("model_id"), "gen")
    if s.get("thumb_for"):
        _preset_thumb_done(s["thumb_for"], eid, img_dir / images[0]["file"] if images else None, "サムネイルの生成を中止しました")
    _arm_idle_stop()


def _run_workflow(eid: str, s: dict):
    """workflow のまま生成 (comfyflow): the graph with this PC's files, checked against the running ComfyUI, then
    once per seed.  Every image the workflow saves is kept."""
    global _kept
    _update(eid, status="running", message="準備中（workflow を確認しています）")
    _set_progress(eid, phase="loading", image=0, count=s["count"], step=0, steps=0, eta_s=None)
    img_dir = config.storage_dir("imagegen")
    img_dir.mkdir(parents=True, exist_ok=True)
    images, durations = [], []
    try:
        graph = comfyflow.load(s["workflow"])
        if graph is None:
            raise RuntimeError("読み込んだ workflow が見つかりません")
        graph = comfyflow.apply_prompts(graph, s["positive"], s["negative"])
        graph, notes, wf_model = comfyflow.resolve_files(graph, comfyflow.local_files(), comfy.stage_model, registry.list())
        comfy._next_job = "imagegen"
        comfy.ensure_started(s.get("attention") or "")
        _kept = True
        info = comfy._get("/object_info", timeout=60)   # which nodes make the empty image (substitute)
        graph, more = comfyflow.substitute(graph, (wf_model or {}).get("family"), info)
        graph = comfyflow.apply_size(graph, s.get("width"), s.get("height"))
        if notes + more:
            _update(eid, warnings=notes + more)
        errors = comfyflow.check(graph, info)
        if errors:
            raise RuntimeError(" ".join(errors))
        _update(eid, message="生成中")
        pipeline = comfy.running() and "run_prompt" not in comfy.__dict__
        queued_pid: str | None = None
        try:
            for i in range(s["count"]):
                if eid in _cancel:
                    break
                t_img = time.time()
                first: list = []
                _set_progress(eid, phase="loading" if i == 0 else "sampling", image=i + 1, step=0, steps=0,
                              eta_s=_eta(durations, s["count"] - i - 1, None))

                def on_progress(step, steps, i=i, first=first):
                    now = time.time()
                    if not first or step < first[-1][1]:   # a workflow may sample more than once (hires): measured per pass
                        first.append((now, step))
                    t0, s0 = first[-1]
                    rate = (now - t0) / (step - s0) if step > s0 else None
                    _set_progress(eid, phase="sampling", image=i + 1, step=step, steps=steps,
                                  eta_s=_eta(durations, s["count"] - i - 1, (steps - step) * rate if rate else None))
                seed = s["seed"] + i
                try:
                    if queued_pid is not None:
                        pid, queued_pid = queued_pid, None
                        out = comfy.wait_prompt(pid, on_progress=on_progress)
                    else:
                        out = comfy.run_prompt(comfyflow.for_run(graph, seed, f"lsimg_{eid}"), on_progress=on_progress)
                except RuntimeError:
                    if eid in _cancel:
                        break
                    raise
                if pipeline and i + 1 < s["count"] and eid not in _cancel:
                    try:
                        queued_pid = comfy.queue_prompt(comfyflow.for_run(graph, s["seed"] + i + 1, f"lsimg_{eid}"))
                    except Exception:
                        queued_pid = None
                outs = [o for o in out if o.get("type", "output") == "output"]
                if not outs:
                    raise RuntimeError("workflow が画像を保存しませんでした")
                for k, o in enumerate(outs):
                    name = f"{eid}_{i}{f'_{k}' if k else ''}_s{seed}.png"
                    take_output(o, img_dir / name)
                    images.append({"file": name, "seed": seed})
                durations.append(time.time() - t_img)
                _update(eid, images=images)
        finally:
            comfy.discard_prompt(queued_pid)
    except Exception as ex:
        _progress.pop(eid, None)
        _update(eid, status="failed", message=f"生成に失敗しました: {ex}", images=images)
        _kept = False
        comfy.after_failure(ex)
        _cancel.discard(eid)
        return
    _progress.pop(eid, None)
    if eid in _cancel:
        _cancel.discard(eid)
        _update(eid, status="cancelled", message=f"中止しました（{len(images)} 枚は残っています）", images=images)
    else:
        _update(eid, status="done", message="完了", images=images)
    if images and wf_model:   # the registered model the workflow used worked on this PC
        registry.mark_checked(wf_model.get("id"), "gen")
    _arm_idle_stop()


def _eta(durations: list[float], images_left: int, this_left: float | None, per_image: float | None = None) -> float | None:
    """Remaining seconds from measured times only: the rest of the current image (from its measured step
    rate) plus the images after it (average of finished images; before the first one finishes, this image's
    sampling time).  None until something has been measured (shown as 計測中)."""
    if durations:
        per = sum(durations) / len(durations)
    elif per_image:
        per = per_image
    else:
        return None if images_left or this_left is None else this_left
    return round((this_left or 0) + images_left * per)


def _arm_idle_stop():
    global _idle_timer
    if _idle_timer:
        _idle_timer.cancel()
    _idle_timer = threading.Timer(KEEP_ALIVE_S, _idle_stop, args=(comfy._uses,))
    _idle_timer.daemon = True
    _idle_timer.start()


def _idle_stop(uses):
    global _kept
    with comfy._lock:
        # another ComfyUI job (comparison, material generation) started since: the process is theirs now
        if _kept and gpu.owner is None and comfy._uses == uses:
            _kept = False
            comfy._stop_locked()


def _stop_kept_comfy():
    """GPU hook: another job (training, evaluation, material generation) takes the GPU.  A job that generates
    with ComfyUI too keeps using the running process (it loads its own model); anything else stops it."""
    global _kept
    if _kept and gpu.owner != LABEL:
        _kept = False
        # a ComfyUI job keeps the loaded model (often the same one, e.g. material made from these settings);
        # ComfyUI unloads it by itself when another needs the room, and that job parks at its end
        if not comfy_user(gpu.owner):
            comfy.stop()


def _park_kept_comfy():
    """GPU hook: material analysis starts.  The analysis needs the VRAM, not the process: the model moves to
    system memory (dropped when that runs short) and ComfyUI keeps running, so the next generation skips the
    start-up and the read from disk.  Before, ComfyUI was stopped here, after every generation that was followed
    by analysis."""
    global _kept
    if _kept and gpu.owner is None:
        _kept = False
        comfy.park()


gpu.on_exclusive(_stop_kept_comfy)
gpu.on_analysis(_park_kept_comfy)
KEEP_COMFY_OWNERS.add(LABEL)


def recover():
    """At startup: requests that were queued or running when the app ended cannot continue."""
    with _lock:
        items = _data(HISTORY, [])
        changed = False
        for e in items:
            if e["status"] in ("queued", "running"):
                e["status"], e["message"] = "cancelled", "アプリの終了で止まりました"
                changed = True
        if changed:
            _save_history(items)
    for e in history():
        if e["status"] == "cancelled" and e["settings"].get("thumb_for"):
            _preset_thumb_done(e["settings"]["thumb_for"], e["id"], None, "アプリの終了で止まりました")
    prune_preset_thumbs()
    prune_refs()


def to_recipe(settings: dict) -> dict:
    """The fields of a material-generation recipe these settings fill in (size and seed are not copied:
    material generation chooses the size per shot and its own seeds)."""
    return {"gen_model_id": settings["model_id"], "loras": settings["loras"], "positive": settings["positive"],
            "negative": settings["negative"], "sampling": dict(settings.get("sampling_overrides") or {})}


def copy_to_project(projects, eid: str, project_id: str | None, name: str | None) -> dict:
    """Copy a result's settings into a character project's material-generation recipe (a new project if
    none is given).  The project's own choices (number of images, excluded angles) are kept; the model the
    LoRA is trained on follows the generation model unless the user chose another one."""
    from .generate import NO_MATERIAL, check_recipe
    e = get_entry(eid)
    if not e:
        raise KeyError(eid)
    # a model material generation cannot use (MiniMax H3-Image): said before a project is made or its recipe replaced
    # (a project pointing at a model no LoRA can be made on was left behind, with the reason shown nowhere)
    src = registry.get(e["settings"].get("model_id"))
    if src and src["family"] in NO_MATERIAL:
        raise ValueError(NO_MATERIAL[src["family"]])
    if project_id:
        p = projects.get(project_id)
        if p.meta("kind") != "character":
            raise ValueError("キャラクターのプロジェクトを選んでください")
    else:
        p = projects.create((name or "").strip() or time.strftime("キャラ_%m%d_%H%M"), "character", None, "include", "generate")
    if p.meta("source") != "generate":
        p.set_meta(source="generate")
    old = p.meta("gen_recipe") or {}
    recipe = {**old, **to_recipe(e["settings"])}
    p.set_meta(gen_recipe=recipe)
    # 参照画像 (SnapRef) is of the image page only: said, so the material is not expected to follow the pictures
    ref_note = ["参照画像はコピーしていません（素材の生成では参照画像を使いません）。キャラクターの見た目は、プロンプトに書いてください。"] \
        if e["settings"].get("ref") else []
    cur = p.meta("model_id")
    changed = bool(registry.get(recipe["gen_model_id"]) and (not cur or cur == old.get("gen_model_id")) and cur != recipe["gen_model_id"])
    if changed:
        p.set_meta(model_id=recipe["gen_model_id"])
    chk = check_recipe(recipe)
    # model_changed: the model the LoRA is trained on followed the generation model (the caller resets what belongs
    # to the previous model); previous_model_id: what it was before
    return {"project_id": p.id, "notes": ref_note + chk["notes"], "check": chk["errors"], "model_changed": changed, "previous_model_id": cur}
