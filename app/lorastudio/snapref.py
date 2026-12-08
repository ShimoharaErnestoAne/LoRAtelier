"""参照画像 (SnapRef): pictures of a character - or of an art style - read while generating, without training a LoRA.

SnapRef (ArcAnima/SnapRef, Apache-2.0 code) is a reference adapter: a file loaded by its own ComfyUI node, never as
a LoRA.  Two kinds, not interchangeable:

  Anima        snapref_v1a / v1b / v2a / v2s ... (weights: CircleStone Labs Non-Commercial, as Anima itself), read by
               ComfyUI-ppm's "Anima Reference (PPM)", which keeps NegPip working.  Modes: the character with its art
               style ("cs"), the character only ("char"), the art style only ("style", v2s files).
  MOSS-Image   SnapRef Moss PRE1 (Apache-2.0 weights, made on MOSS-Image Base), read by the SnapRef Moss node (bundled
               from the SnapRef repository).  One mode: the character comes with the look of its picture.

This module holds what the image page needs around the graph (evaluate.build_t2i makes the nodes): the form's "ref"
entry, its checks, the choice of the adapter file, the stored pictures and the names ComfyUI finds them by.
Nothing here has been run with the real adapters on a GPU.
"""
from __future__ import annotations

import hashlib
import io
import os
import threading
from pathlib import Path

from . import config
from .models import FAMILY_LABEL, REF_MODES, library

FAMILIES = ("anima", "moss_image")
# pictures per request: the SnapRef Moss node takes four; SnapRef's own Anima node offers eight
MAX_IMAGES = {"anima": 8, "moss_image": 4}
MODE_LABEL = {"cs": "キャラクターと画風", "char": "キャラクターだけ", "style": "画風だけ"}
PREFIX = "ref_"   # the stored pictures' names: apart from the image-to-image sources, whose names are hashes too
# what to add from おすすめのモデル when a family has no adapter
CATALOG_NAME = {"anima": "SnapRef v2s PRE1（Anima の参照画像用）", "moss_image": "SnapRef Moss PRE1（MOSS-Image の参照画像用）"}
# SnapRef Moss was evaluated with 28 steps, CFG 4, euler / simple and skip-layer guidance on block 22 (its README and
# workflows); what the user set in 詳細 is kept
MOSS_SAMPLING = {"steps": 28, "cfg": 4.0, "sampler": "euler", "scheduler": "simple"}


# ======================================================================== the stored pictures
def save_image(data: bytes, folder: Path) -> dict:
    """Store a reference picture as PNG, upright, one file per content.  Transparency is kept: SnapRef Moss reads
    only the opaque part of a picture (its character), so a cut-out picture must stay cut out."""
    from PIL import Image, ImageOps
    try:
        with Image.open(io.BytesIO(data)) as im0:
            im = ImageOps.exif_transpose(im0)   # photos taken sideways
            alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
            out = im.convert("RGBA" if alpha else "RGB")
            if alpha and out.getchannel("A").getextrema()[0] >= 250:   # nothing transparent in it
                out, alpha = out.convert("RGB"), False
    except Exception:
        raise ValueError("画像として開けません（PNG / JPEG / WebP などに対応）") from None
    name = PREFIX + hashlib.sha256(data).hexdigest()[:20] + ".png"
    f = folder / name
    if not f.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.{threading.get_ident()}.part")
        out.save(tmp, "PNG")
        os.replace(tmp, f)
    return {"name": name, "size": list(out.size), "transparent": alpha}


def image_file(folder: Path, name) -> Path | None:
    """The stored picture of that name (only names this module made), None when it is not there."""
    base = Path(str(name or "")).name
    f = folder / base
    return f if base.startswith(PREFIX) and base.endswith(".png") and f.is_file() else None


def stage_image(src: Path, family: str) -> str:
    """The name ComfyUI's LoadImage finds the picture by (a copy in its input folder).  MOSS-Image: as stored (the
    node takes the transparent part from LoadImage's mask).  Anima: on white, since LoadImage hands the node whatever
    colour a PNG stores under its transparent part (often black)."""
    from .evaluate import COMFY_INPUT
    COMFY_INPUT.mkdir(parents=True, exist_ok=True)
    flat = family != "moss_image"
    dest = COMFY_INPUT / (src.stem + "_w.png" if flat else src.name)
    stamp = src.stat()
    try:   # made from this very file (a copy cut short, or of an older picture of the same name, is made again);
        # the time within 2 s: drives without NTFS keep it only that exactly
        fresh = abs(dest.stat().st_mtime_ns - stamp.st_mtime_ns) < 2_000_000_000 and (flat or dest.stat().st_size == stamp.st_size)
    except OSError:
        fresh = False
    if not fresh:
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}.part")
        if flat:
            from PIL import Image
            with Image.open(src) as im:
                if im.mode == "RGBA":
                    rgb = Image.new("RGB", im.size, (255, 255, 255))
                    rgb.paste(im, mask=im.getchannel("A"))
                else:
                    rgb = im.convert("RGB")
                rgb.save(tmp, "PNG")
        else:
            import shutil
            shutil.copyfile(src, tmp)
        os.utime(tmp, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        os.replace(tmp, dest)
    return dest.name


def staged_names(name: str) -> list[str]:
    """The names a stored picture may have in ComfyUI's input folder (removed with the picture)."""
    return [name, Path(name).stem + "_w.png"]


# ======================================================================== the form's entry
def _num(v, default: float, low: float, high: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return default if x != x else max(low, min(high, x))


def clean(ref) -> dict | None:
    """The form's "ref" in its one shape, None when no picture is chosen:
    {"images": [{"name", "weight"}], "mode", "strength", "fidelity", "adapter"}.  weight: how much a picture counts
    against the others; strength: how strongly the pictures are read (1 = as the adapter was trained, 0 = off);
    fidelity: 1 keeps every detail, lower leaves the prompt more room; adapter: the file chosen ("" = chosen here)."""
    if not isinstance(ref, dict):
        return None
    images, seen = [], set()
    for im in ref.get("images") or []:
        name = Path(str((im or {}).get("name") or "")).name if isinstance(im, dict) else ""
        if name and name not in seen:
            seen.add(name)
            images.append({"name": name, "weight": round(_num(im.get("weight"), 1.0, 0.05, 2.0), 3)})
    if not images:
        return None
    mode = ref.get("mode") if ref.get("mode") in REF_MODES else "cs"
    return {"images": images[:max(MAX_IMAGES.values())], "mode": mode, "strength": round(_num(ref.get("strength"), 1.0, 0.0, 2.0), 3),
            "fidelity": round(_num(ref.get("fidelity"), 1.0, 0.0, 1.0), 3), "adapter": str(ref.get("adapter") or "")}


def mode_for(family: str | None, mode: str) -> str:
    """SnapRef Moss has one mode (the character with the look of its picture)."""
    return mode if family == "anima" else "cs"


# ======================================================================== the adapter file
def adapters(family: str) -> list[dict]:
    """The family's reference adapters in the model folders, the ones with the most modes first, then the newest."""
    def key(a):
        try:
            mtime = os.path.getmtime(a["path"])
        except OSError:
            mtime = 0
        return (-len(a["modes"]), -mtime)
    return sorted(library.ref_adapters(family), key=key)


def pick(family: str, mode: str, wanted: str = "", found: list[dict] | None = None) -> dict | None:
    """The adapter a request uses: the one chosen in the form when it is there and knows the mode, else the first
    of the family's that knows the mode.  None: there is none."""
    found = adapters(family) if found is None else found
    mode = mode_for(family, mode)
    ok = [a for a in found if mode in a["modes"]]
    return next((a for a in ok if wanted and os.path.normcase(a["path"]) == os.path.normcase(wanted)), None) or (ok[0] if ok else None)


def matting() -> dict:
    """Whether SnapRef Moss can remove a picture's background: onnxruntime in ComfyUI's environment (its folder in
    site-packages: no Python is started) and isnetis.onnx in models/snapref_moss."""
    from .evaluate import Comfy
    site = config.COMFY_PYTHON.parent.parent / "Lib" / "site-packages"
    return {"onnxruntime": (site / "onnxruntime").is_dir(), "model": Comfy._matting() is not None}


# ======================================================================== checks
def check(ref: dict | None, model: dict | None, folder: Path, *, edit: bool = False, regions: bool = False) -> tuple[list[str], list[str]]:
    """(errors, notes) of a form's reference pictures with the chosen model.  ref: clean()'s.  edit: the request edits
    its source image with a MOSS-Image edit LoRA; regions: it has left / right prompts."""
    if not ref or not model:
        return [], []
    fam = model.get("family")
    label = FAMILY_LABEL.get(fam, fam)
    if fam not in FAMILIES:
        return [f"参照画像は Anima と MOSS-Image で使えます。{label} では使えないので、参照画像を外すか、モデルを変えてください。"], []
    errors, notes = [], []
    if any(not image_file(folder, im["name"]) for im in ref["images"]):
        errors.append("参照画像の一部が見つかりません。外してから、もう一度選んでください。")
    if len(ref["images"]) > MAX_IMAGES[fam]:
        errors.append(f"{label} で使える参照画像は {MAX_IMAGES[fam]} 枚までです（いま {len(ref['images'])} 枚）。減らしてください。")
    found = adapters(fam)
    mode = mode_for(fam, ref["mode"])
    if not found:
        errors.append(f"参照画像を使うには、{label} 用の参照アダプター（SnapRef）が必要です。「設定」の「おすすめのモデル」から"
                      f"「{CATALOG_NAME[fam]}」を追加してください。")
    elif not pick(fam, mode, ref["adapter"], found):
        errors.append(f"いまある参照アダプターは「{MODE_LABEL[mode]}」に対応していません。「設定」の「おすすめのモデル」から"
                      f"「{CATALOG_NAME[fam]}」を追加するか、参照のしかたを変えてください。")
    elif ref["adapter"] and not any(os.path.normcase(a["path"]) == os.path.normcase(ref["adapter"]) for a in found):
        notes.append("選んでいた参照アダプターが見つからないため、いまあるものを使います。")
    if edit:
        errors.append("参照画像と、編集用 LoRA での元画像の編集は、一緒には使えません。参照画像か、編集用 LoRA（または元画像）を外してください。")
    if regions and fam == "anima":
        notes.append("参照画像を使うときは、「左右で描き分ける」は使いません。")
    if ref["strength"] <= 0:
        notes.append("参照画像の強さが 0 のため、参照画像を使わずに生成します。")
    if fam == "moss_image":
        if model.get("variant") != "moss_image_base":
            notes.append("SnapRef Moss は MOSS-Image Base で作られたアダプターです。Base 以外での効き方は確かめられていません。")
        m = matting()
        if not (m["onnxruntime"] and m["model"]):
            notes.append("参照画像の背景を取り除く部品が入っていないため、背景が透明でない画像は、背景ごと読みます"
                         "（背景が結果に出ることがあります）。「設定」の「おすすめのモデル」から"
                         f"「{CATALOG_NAME['moss_image']}」を追加すると入ります。背景が透明な画像は、そのまま使えます。")
    elif model.get("variant") == "anima29":
        notes.append("SnapRef は Anima base v1.0 で作られたアダプターです。Anima 2.9B での効き方は確かめられていません。")
    return errors, notes


def settings(ref: dict | None, model: dict | None) -> dict | None:
    """What a request keeps of the form's reference pictures: the pictures the family takes, the mode it knows, and
    the adapter file chosen for it (path and name).  None: nothing to read."""
    if not ref or not model or model.get("family") not in FAMILIES or ref["strength"] <= 0:
        return None
    fam = model["family"]
    a = pick(fam, ref["mode"], ref["adapter"])
    if not a:
        return None
    return {"images": ref["images"][:MAX_IMAGES[fam]], "mode": mode_for(fam, ref["mode"]), "strength": ref["strength"],
            "fidelity": ref["fidelity"], "adapter": a["path"], "adapter_name": a["name"]}
