"""Add-on installation: model files from the catalog, plus what some models need besides their files
(tokenizer files for the training engine, optional engines such as a ComfyUI custom node).

Nothing here runs at setup: a model and its extras are fetched when the user adds that model, so the
first setup stays small.  Optional engines are pinned in engines.lock.json like the main engines.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import config
from .enginefetch import MARK as BUNDLE_MARK   # in a copy made without git: the commit the files are from
from .enginefetch import fetch_archive, forget_mark, head_commit
from .events import bus
from .models import CATALOG, catalog_entry, registry, trainable
from .remote import NoAuthOffHost

LOCK_FILE = config.ROOT / "engines.lock.json"
_state: dict[str, dict] = {}
_lock = threading.Lock()


def state() -> dict:
    return _state


def _lockfile() -> dict:
    return json.loads(LOCK_FILE.read_text(encoding="utf-8"))


def engine_dir(name: str) -> Path:
    e = _lockfile()["engines"][name]
    return config.ROOT / e.get("path", f"engines/{name}")


_ready: dict[str, tuple] = {}   # name -> (time, result): the catalog asks for each entry on every redraw


def engine_ready(name: str) -> bool:
    import time
    hit = _ready.get(name)
    if hit and time.time() - hit[0] < 30:
        return hit[1]
    ok = _engine_ready(name)
    _ready[name] = (time.time(), ok)
    return ok


def _engine_ready(name: str) -> bool:
    e = _lockfile()["engines"].get(name)
    if not e:
        return False
    d = engine_dir(name)
    # read from the folder, never by starting git: LoRAtelier is used on PCs without git, and this is asked on every
    # ComfyUI start and every redraw of the model list
    return (head_commit(d) == e["commit"] and (not e.get("patch") or _patch(e).applied(d))
            and (not e.get("env_lock") or env_ready(e)))


def _patch(e: dict):
    """Local fix applied on top of a pinned commit (the patch file says why)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ls_patch", config.ROOT / e["patch"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _use_local_git() -> None:
    """The portable git an older setup fetched into tools/git goes on PATH (git is used only to update a folder
    that git made, see _fetch_engine; nothing needs it)."""
    local = config.ROOT / "tools" / "git" / "cmd"
    path = os.environ.get("PATH", "")
    if (local / "git.exe").exists() and str(local) not in path.split(os.pathsep):
        os.environ["PATH"] = str(local) + (os.pathsep + path if path else "")


def _run(argv: list[str], cwd: Path | None = None):
    r = subprocess.run([str(a) for a in argv], cwd=str(cwd) if cwd else None, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{Path(str(argv[0])).name} が失敗しました: {(r.stderr or r.stdout)[-600:]}")
    return r.stdout


def _fetch_engine(e: dict, d: Path) -> None:
    """The engine's files at its pinned commit into d.  From GitHub's zip, which needs no git.  Only a folder that
    git made earlier is updated with git, when git runs (it also removes the files the new version dropped); when
    that does not work, the zip is written over the folder."""
    _use_local_git()
    sub = e.get("subdir") or ""   # the engine is one folder of its repository (SnapRef Moss): never a git checkout
    if not sub and (d / ".git").is_dir() and shutil.which("git"):
        # safe.directory: git refuses folders it thinks belong to another user (exFAT drives, copied folders)
        git = ["git", "-c", f"safe.directory={d.as_posix()}", "-C", str(d)]
        try:
            if e.get("fetch"):   # e.g. a pull request head that is not on any branch
                _run([*git, "fetch", "origin", e["fetch"]])
            else:
                _run([*git, "fetch", "--depth", "200", "origin"])
                if subprocess.run([*git, "cat-file", "-e", e["commit"] + "^{commit}"], capture_output=True).returncode:
                    _run([*git, "fetch", "origin", e["commit"]])
            _run([*git, "checkout", "--force", e["commit"]])
            forget_mark(d)
            if head_commit(d) == e["commit"]:
                return
        except (RuntimeError, OSError) as ex:   # git is there but does not work (blocked, a broken checkout)
            print(f"LoRAtelier: {d.name} を git で更新できなかったため、zip で取得します（{ex}）", flush=True)
    fetch_archive(e["url"], e["commit"], d, subdir=sub)


def install_engine(name: str, st: dict | None = None) -> None:
    """Fetch an optional engine at its pinned commit and install its pinned pip packages into the env
    it belongs to.  Idempotent.  Works on a PC without git.  An engine with an env of its own ("env_lock": ai-toolkit)
    gets that env made here (st: the download state, whose message says what is being done)."""
    _ready.pop(name, None)
    e = _lockfile()["engines"][name]
    d = engine_dir(name)
    if head_commit(d) != e["commit"] and not _place_bundled(name, e, d):   # the zip's own copy first: no network
        _fetch_engine(e, d)
    if e.get("patch"):
        _patch(e).apply(d)
    if e.get("env_lock"):
        ensure_env(e, st)
    if e.get("pip"):
        py = config.ENVS_DIR / e["env"] / "Scripts" / "python.exe"
        uv = shutil.which("uv") or (config.ROOT / "tools" / "uv" / "uv.exe")
        if Path(uv).exists() or shutil.which("uv"):
            _run([uv, "pip", "install", "--python", str(py), *e["pip"]])
        else:   # the envs are created with pip seeded
            _run([py, "-m", "pip", "install", *e["pip"]])
    _ready.pop(name, None)   # a check made during the install is out of date


# ------------------------------------------------------------------ an engine's own Python environment
# ai-toolkit (MiniMax H3-Image training) needs torch 2.13 / transformers 5, which cannot share envs/train (torch 2.8).
# Its env is made only when a model that needs it is added (several GB), never by setup.bat for everyone.
ENV_MARK = ".lorastudio_env"   # in the env folder: what it was made from (lock file, CUDA build); written last


def _uv() -> str:
    """The uv setup.bat fetched (tools/uv), else one on PATH."""
    local = config.ROOT / "tools" / "uv" / "uv.exe"
    if local.exists():
        return str(local)
    found = shutil.which("uv")
    if not found:
        raise RuntimeError("uv（Python の環境を作る道具）が見つかりません。setup.bat を一度実行してから、もう一度追加してください。")
    return found


def _uv_env() -> dict:
    """As setup_env.py: the uv-managed Python in tools/python, the package cache in tools/uv-cache."""
    return dict(os.environ, UV_PYTHON_INSTALL_DIR=os.environ.get("UV_PYTHON_INSTALL_DIR", str(config.ROOT / "tools" / "python")),
                UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR", str(config.ROOT / "tools" / "uv-cache")))


def env_python(e: dict) -> Path:
    return config.ENVS_DIR / e["env"] / "Scripts" / "python.exe"


def _env_mark(e: dict, flavor: str) -> str:
    lock = (config.ENVS_DIR / e["env_lock"]).read_bytes()
    raw = json.dumps([e.get("env_python"), e.get("env_torch"), flavor], sort_keys=True).encode() + b"\0" + lock
    return hashlib.sha256(raw).hexdigest()


def env_ready(e: dict) -> bool:
    """The env was made from this lock file (a lock file changed by an update makes it out of date).  Read from the
    mark file only: no Python is started (asked on every redraw of the model list)."""
    try:
        made = json.loads((config.ENVS_DIR / e["env"] / ENV_MARK).read_text(encoding="utf-8"))
        return env_python(e).exists() and made.get("mark") == _env_mark(e, made.get("flavor", ""))
    except (OSError, ValueError, KeyError, AttributeError):
        return False


def _nvidia_cuda() -> tuple[int, int] | None:
    """The highest CUDA version the NVIDIA driver runs, from nvidia-smi's banner ("CUDA Version: 13.0", on recent
    Windows drivers "CUDA UMD Version: 13.0"), as ai-toolkit's manager/detect.py reads it.  None: not known."""
    import re
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=15,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"CUDA(?:\s+[A-Z]+)?\s+Version:\s*([0-9]+)\.([0-9]+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def aitk_flavor(cuda: tuple[int, int] | None) -> str:
    """The CUDA build of torch for the driver, as ai-toolkit's manager/spec.py _cuda_flavor chooses it: cu130 from
    CUDA 13.0 (and when the version is not known), cu126 from 12.6.  Older drivers cannot run the pinned torch.
    (The engine also refuses cu126 for Blackwell GPUs; a driver new enough for those reports 13.0 or higher.)"""
    if cuda is None or cuda >= (13, 0):
        return "cu130"
    if cuda >= (12, 6):
        return "cu126"
    raise RuntimeError(f"NVIDIA のドライバーが古いため、MiniMax H3-Image の学習エンジンを入れられません（このドライバーが対応する CUDA は "
                       f"{cuda[0]}.{cuda[1]} で、12.6 以上が必要です）。ドライバーを更新してから、もう一度追加してください。")


def ensure_env(e: dict, st: dict | None = None) -> Path:
    """Make (or bring up to date) the engine's env from its lock file: Python of its own version (uv-managed, no
    Python on the PC needed), the pinned packages, and torch in the CUDA build the driver runs.  Idempotent; an env
    whose mark does not match is installed into again (uv only changes what differs).  -> the env's python.exe."""
    py, d = env_python(e), config.ENVS_DIR / e["env"]
    if env_ready(e):
        return py
    flavor = aitk_flavor(_nvidia_cuda())
    uv, env = _uv(), _uv_env()

    def say(msg):
        if st is not None:
            st["message"] = msg

    def run(argv):
        r = subprocess.run([str(a) for a in argv], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=env, cwd=str(config.ROOT), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            raise RuntimeError(f"学習エンジンの環境（envs\\{e['env']}）を作れませんでした: {(r.stderr or r.stdout)[-800:]}")
        return r.stdout

    (d / ENV_MARK).unlink(missing_ok=True)   # not ready until all of it is in
    if py.exists() and subprocess.run([str(py), "-c", "pass"], capture_output=True).returncode:
        shutil.rmtree(d, ignore_errors=True)   # e.g. the folder was moved: the env points at a Python that is gone
    if not py.exists():
        say(f"学習エンジンの環境を作っています（Python {e['env_python']}）")
        run([uv, "venv", str(d), "--python", e["env_python"], "--python-preference", "only-managed", "--seed"])
    pins = [f"{k}=={v}+{flavor}" for k, v in (e.get("env_torch") or {}).items()]
    say(f"学習エンジンの部品を入れています（torch の {flavor} 版など。数 GB あり、時間がかかります）")
    run([uv, "pip", "install", "--python", str(py), "-r", str(config.ENVS_DIR / e["env_lock"]), *pins,
         "--extra-index-url", f"https://download.pytorch.org/whl/{flavor}", "--index-strategy", "unsafe-best-match"])
    out = run([py, "-c", "import torch; print(torch.__version__)"]).strip()
    if flavor not in out:
        raise RuntimeError(f"学習エンジンの環境に入った torch が想定と違います（{out}、想定は {flavor} 版）。")
    (d / ENV_MARK).write_text(json.dumps({"mark": _env_mark(e, flavor), "flavor": flavor, "torch": out}), encoding="utf-8")
    return py


PPM = "ComfyUI-ppm"
MOSS_EDIT = "ComfyUI-Moss-Image-Edit-Native"   # MOSS-Image edit LoRAs (instruction editing from a source image)
RGTHREE = "rgthree-comfy"   # rgthree's nodes in workflows read from images (SDXL Empty Latent Image ...)
SNAPREF_MOSS = "SnapRef-Moss"   # MOSS-Image reference pictures (ArcAnima/SnapRef, its folder comfyui_nodes/snapref_moss)
_tried: set[str] = set()


def ppm_ready() -> bool:
    return engine_ready(PPM)


def bundled_dir(name: str) -> Path:
    """An engine shipped in the zip (engines/bundled/<name>, with its LICENSE and BUNDLE_MARK).  It cannot sit at
    its place under engines/ComfyUI: setup clones ComfyUI into that folder, which must then be empty."""
    return config.ROOT / "engines" / "bundled" / name


def ensure_ppm() -> bool:
    return ensure_node(PPM)


def _place_bundled(name: str, e: dict, d: Path) -> bool:
    """The zip's own copy of an engine (engines/bundled/<name>) put at d, when it is the pinned commit.  False: there
    is no such copy, it is another commit, or d is a git checkout (updated by git instead)."""
    src = bundled_dir(name)
    mark = src / BUNDLE_MARK
    bundled = mark.read_text(encoding="utf-8").strip() if mark.is_file() else None   # no bundled copy: fetched
    if (d / ".git").exists() or bundled != e["commit"]:
        return False
    # copied under another name first: a copy cut off halfway (the app closed) must not be left in place looking
    # ready (its BUNDLE_MARK may already be there).  ".disabled": ComfyUI skips such folders in custom_nodes
    tmp = d.with_name(d.name + ".copying.disabled")
    if tmp.exists():
        shutil.rmtree(tmp)
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, tmp)
    if d.exists():
        shutil.rmtree(d)   # an older bundled copy
    os.replace(tmp, d)
    return True


def ensure_node(name: str) -> bool:
    """A custom node pack (ComfyUI-ppm: NegPip, Attention Couple, ...; ComfyUI-Moss-Image-Edit-Native; SnapRef Moss)
    is put in place the first time ComfyUI starts: copied from the zip's bundled copy when it is the pinned commit,
    else fetched from GitHub as a zip (small; no git needed).  From the bundled copy nothing else is done: the pip
    packages an engine lists come with the catalog entry that needs them (install_engine).  Tried once per run:
    when neither works, generation goes on without it."""
    if engine_ready(name):
        return True
    if name not in _tried:
        _tried.add(name)
        e, d = _lockfile()["engines"][name], engine_dir(name)
        try:
            if not _place_bundled(name, e, d):
                install_engine(name)
        except Exception as ex:
            print(f"LoRAtelier: {name} を用意できませんでした（{ex}）", flush=True)
        _ready.pop(name, None)
    return engine_ready(name)


def fetch_tokenizers(repos: list) -> None:
    """Tokenizer / config files the training engine loads from Hugging Face on first use, fetched now so
    that training later runs offline."""
    code = ("import sys, json\nfrom huggingface_hub import snapshot_download as d\n"
            "for repo, pats in json.loads(sys.argv[1]):\n    d(repo, allow_patterns=pats)\n")
    try:
        _run([config.TRAIN_PYTHON, "-c", code, json.dumps(repos)])
    except RuntimeError as e:
        # huggingface_hub's own words for "log in / accept the terms" (not any "401" in the output: a line
        # number or a commit hash has those digits too)
        if any(s in str(e) for s in ("GatedRepoError", "401 Client Error", "403 Client Error")):
            raise NeedLogin(str(e)) from e
        raise


class NeedLogin(Exception):
    """Hugging Face answered 401 / 403: the model needs a login and the acceptance of its terms."""


# ======================================================================== model files
def _existing(names: list[str], gb: float) -> Path | None:
    """A whole file of the same name (or a known other name of the same file) and about the same size anywhere
    under models/ (e.g. fetched by an older version into models/sdxl), so it is not downloaded twice.  A copy
    that was cut off is passed over (_whole), not registered in place of the download."""
    for f in (f for n in names for f in config.MODELS_DIR.rglob(n)):
        if f.is_file() and _whole(f, gb):
            return f
    return None


def _comfy_existing(names: list[str], gb: float) -> Path | None:
    """The same file in the ComfyUI folders set in the settings (name and about the same size)."""
    from .linking import COMFY_SUBDIRS, comfy_dir
    from .models import comfy_model_dirs
    cd = comfy_dir()
    if not cd:
        return None
    for d in (d / s for d in comfy_model_dirs(cd) for s in COMFY_SUBDIRS):
        if not d.is_dir():
            continue
        for f in (f for n in names for f in d.rglob(n)):
            if f.is_file() and _whole(f, gb):
                return f
    return None


MAIN_KEYS = ("ckpt", "gen", "turbo")   # the model itself; a text encoder / VAE is shared by other models of the family


_addon_hit: dict[str, tuple] = {}   # addon entry id -> (time, its files' places or None)


def addon_files(entry: dict) -> dict | None:
    """Where the files of an "addon" catalog entry are (key -> path), None when one is missing.  An addon is not a
    model: its files serve every model of a family (a reference adapter).  Each file is looked for in its own
    folder, else anywhere under models/ (asked on every redraw of the catalog: kept for a few seconds)."""
    hit = _addon_hit.get(entry["id"])
    if hit and time.time() - hit[0] < 10:
        return hit[1]
    out = {}
    for key, f in entry["files"].items():
        name = _save_name(f)
        here = config.MODELS_DIR / f[3] / name
        found = here if here.is_file() and _whole(here, f[2]) else _existing([name], f[2])
        if not found:
            out = None
            break
        out[key] = str(found)
    _addon_hit[entry["id"]] = (time.time(), out)
    return out


def installed(entry: dict, models: list[dict] | None = None) -> dict | None:
    """The registered model that holds this catalog entry's main file, if any.  models: registry.list() taken once
    by a caller that asks for many entries.  An "addon" entry: {"id": "addon", "files": ...} when its files are there."""
    if entry.get("addon"):
        files = addon_files(entry)
        return {"id": "addon", "files": files} if files else None

    def main(files: dict) -> dict:
        return {k: f for k, f in files.items() if k in MAIN_KEYS}
    # the model's own file only: another model of the same family (a fine-tune registered with the family's usual
    # text encoder and VAE) is not this one, and must not make it show as added
    names = {_save_name(f).lower() for f in main(entry["files"]).values() if f} | \
        {_save_name(ch["file"]).lower() for chs in main(entry.get("choices", {})).values() for ch in chs} | \
        {n.lower() for ns in main(entry.get("aliases", {})).values() for n in ns}
    for m in registry.list() if models is None else models:
        if m.get("variant") != entry["variant"] or m["missing"]:
            continue
        if entry.get("merge"):   # an add-on to a model: installed when all of its files are there
            have = {Path(p).name.lower() for p in m["files"].values() if p}
            if all(_save_name(f).lower() in have for f in entry["files"].values() if f) and \
                    all(any(_save_name(ch["file"]).lower() in have for ch in chs) for chs in entry.get("choices", {}).values()):
                return m
        elif any(Path(p).name.lower() in names for p in main(m["files"]).values() if p):
            return m
    return None


def _save_name(f: tuple) -> str:
    """File name under models/: the 5th item when the source name is generic (e.g. a Diffusers VAE)."""
    return f[4] if len(f) > 4 else Path(f[1]).name


def resolve_files(entry: dict, choices: dict | None = None) -> dict:
    """The entry's files with the user's (or the recommended) choice filled in."""
    files = dict(entry["files"])
    for key, opts in entry.get("choices", {}).items():
        want = (choices or {}).get(key) or recommend(entry, key)
        ch = next((o for o in opts if o["id"] == want), None)
        if not ch:
            raise ValueError(f"選択肢がありません: {want}")
        files[key] = ch["file"]
    return files


def recommend(entry: dict, key: str) -> str:
    """Choice that suits the GPU: the first whose VRAM bracket contains this GPU's VRAM."""
    opts = entry["choices"][key]
    vram = _vram_gb()
    if vram is None:
        return opts[0]["id"]
    return next((o["id"] for o in opts if vram < o["max_vram"]), opts[-1]["id"])


_vram: list = []


def _vram_gb() -> float | None:
    """The GPU's total VRAM, asked once (nvidia-smi per choice made the catalog slow to open)."""
    if not _vram:
        from .gpu import query_gpus
        gpus = query_gpus()
        if not gpus:
            return None   # asked again next time (e.g. the driver was busy)
        _vram.append(gpus[0]["vram_total_mb"] / 1024)
    return _vram[0]


class Cancelled(Exception):
    """The user pressed キャンセル: the half-fetched file is removed (nothing is left to continue)."""


_opener = urllib.request.build_opener(NoAuthOffHost)   # the token stays on huggingface.co (remote.NoAuthOffHost)
_in_flight: dict[str, threading.Lock] = {}   # destination file -> lock (two catalog entries can share a file)


def _whole(f: Path, gb: float | None) -> bool:
    """Is the file at f the catalog file: about the listed size and, for safetensors, complete by its own header."""
    from .remote import _incomplete
    try:
        if gb is not None and abs(f.stat().st_size / 1e9 - gb) > max(0.02 * gb, 0.05):
            return False
        return _incomplete(f, f.name, None) is None
    except OSError:
        return False


def _free_name(dest: Path) -> Path:
    """dest, or name_2.ext, name_3.ext ... : a name no file has (an existing file is never overwritten)."""
    base, n, cand = dest.stem, 2, dest
    while cand.exists():
        cand = dest.with_name(f"{base}_{n}{dest.suffix}")
        n += 1
    return cand


def _url(repo: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


def _part_file(url: str, dest: Path) -> Path:
    return dest.with_name(f"{dest.name}.{hashlib.sha1(url.encode()).hexdigest()[:12]}.part")


def _part_gb(repo: str, path: str, dest: Path) -> float:
    """GB of this file an interrupted download left (the next one continues it, so it needs that much less)."""
    try:
        return _part_file(_url(repo, path), _free_name(dest)).stat().st_size / 1e9
    except OSError:
        return 0.0


def _download(repo: str, path: str, dest: Path, token: str | None, st: dict, gb: float | None = None) -> Path:
    """Resumable: an interrupted download continues from the .part file.  The .part is named after the
    source URL, so a different file saved under the same name never continues it.  Returns where the file is:
    dest, or a free name next to it when dest holds some other file (a cut-off manual copy, or another
    model's file with the same generic name such as ae.safetensors), which is left as it is."""
    url = _url(repo, path)
    with _lock:
        guard = _in_flight.setdefault(str(dest).lower(), threading.Lock())
    with guard:
        if dest.exists():
            if _whole(dest, gb):   # fetched meanwhile by another entry that shares this file
                st["done_bytes"] += dest.stat().st_size
                return dest
            dest = _free_name(dest)
        tmp = _part_file(url, dest)
        from .remote import drop_part, with_retries
        base = st["done_bytes"]   # what the files before this one counted: each try counts this file from there
        try:
            # a connection that drops part way is continued from the .part by itself, a few times
            with_retries(st, lambda: _fetch_part(url, tmp, dest, token, st, base), Cancelled,
                         lambda: bus.publish("download", id=st.get("id"), state="running"))   # the countdown on the page
        except Cancelled:
            drop_part(tmp)
            raise
        tmp.replace(dest)
        drop_part(tmp)   # the ETag note of the .part
        return dest


def _fetch_part(url: str, tmp: Path, dest: Path, token: str | None, st: dict, base: int) -> None:
    """One try of a catalog file into its .part, continuing what is there.  remote.CutOff: it stopped part way."""
    from .remote import CutOff, resume_headers, resumed, retryable_http
    have = tmp.stat().st_size if tmp.exists() else 0
    st["done_bytes"] = base
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    for k, v in resume_headers(tmp, have).items():   # Range, and If-Range with the ETag noted for this .part
        req.add_header(k, v)
    expected = None
    try:
        with _opener.open(req, timeout=60) as r:
            # 0: the server sent the whole file (it ignored the range, or the file was replaced at the source
            # since the .part was begun): start over
            have = resumed(tmp, r, have)
            length = r.headers.get("Content-Length")
            expected = have + int(length) if length and length.isdigit() else None
            st["done_bytes"] += have
            with open(tmp, "ab" if have else "wb") as f:
                while chunk := r.read(8 << 20):
                    if st.get("cancel"):
                        raise Cancelled
                    f.write(chunk)
                    st["done_bytes"] += len(chunk)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise NeedLogin(str(e)) from e
        if e.code == 416 and have:   # 416: the .part is already whole (the last try ended after the last byte)
            pass
        elif retryable_http(e.code):
            raise CutOff(f"{dest.name} の配布元のサーバーが一時的に応答できませんでした（HTTP {e.code}）。") from e
        else:
            raise
    except OSError as e:   # timeout, reset: the .part is kept and continued
        from .remote import disk_full
        if disk_full(e):
            raise RuntimeError(f"空き容量がなくなったため、{dest.name} のダウンロードを中断しました。"
                               "空きを増やしてからもう一度追加すると、続きから取得します。") from e
        raise CutOff(f"{dest.name} のダウンロード中に接続が切れました。") from e
    # read() returns b"" when the connection drops early: a short file must not be installed.  Without a length
    # from the server, a safetensors file is checked against its own header
    from .remote import _incomplete
    short = _incomplete(tmp, dest.name, expected)
    if short:
        raise CutOff(f"{dest.name} のダウンロードが途中で切れました（{short}）。")


def cancel(cid: str) -> bool:
    """Stops at the next 8MB chunk, or before the next step (an engine install already running finishes)."""
    st = _state.get(cid)
    if not st or st.get("state") != "running":
        return False
    st.update(cancel=True, message="キャンセル中")
    return True


def start(cid: str, token: str | None = None, choices: dict | None = None) -> dict:
    entry = catalog_entry(cid)
    if not entry:
        raise KeyError(cid)
    if entry.get("deferred"):
        raise ValueError(entry.get("note") or "このモデルは現在追加できません。")
    same = (lambda m: m.get("family") == entry["family"]) if entry.get("addon") else (lambda m: m.get("variant") == entry["variant"])
    if entry.get("needs_model") and not any(same(m) for m in registry.list()):
        raise ValueError(entry["needs_model"])   # an add-on with nothing to add it to: do not download it in vain
    with _lock:
        if _state.get(cid, {}).get("state") == "running":
            return _state[cid]
        files = resolve_files(entry, choices)
        total = int(sum(f[2] for f in files.values()) * 1e9)
        st = {"state": "running", "done_bytes": 0, "total_bytes": total, "error": None, "message": "準備中", "started": time.time()}
        _state[cid] = st
    threading.Thread(target=_work, args=(entry, files, token, st), daemon=True, name=f"addon-{cid}").start()
    bus.publish("download", id=cid, state="running")
    return st


def _work(entry: dict, sources: dict, token: str | None, st: dict) -> None:
    try:
        files = {}
        for key, f in sources.items():
            if st.get("cancel"):
                raise Cancelled
            repo, path, gb, sub = f[:4]
            name = _save_name(f)
            hit = _existing([name, *entry.get("aliases", {}).get(key, [])], gb)
            if hit:
                files[key] = str(hit)
                st["done_bytes"] += hit.stat().st_size
                continue
            dest = config.MODELS_DIR / sub / name
            hit = _comfy_existing([name, *entry.get("aliases", {}).get(key, [])], gb)
            if hit:   # ComfyUI has it: one copy on disk (hard link), or used where it is on another drive
                from .linking import same_drive
                linked = False
                if same_drive(hit, dest):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(hit, dest)
                        linked = True
                    except OSError:
                        pass   # a drive without hard links (exFAT, FAT32): used where it is, as on another drive
                # an addon's files are found by looking in the folders under models/ (they are in no model's record):
                # one that cannot be linked there is downloaded
                if linked or not entry.get("addon"):
                    files[key] = str(dest if linked else hit)
                    st["done_bytes"] += hit.stat().st_size
                    continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(dest.parent).free / 1e9
            need = max(0.0, gb - _part_gb(repo, path, dest))   # what an interrupted download already fetched is there
            if free < need + 2:
                raise RuntimeError(f"空き容量が不足しています（{name} にあと約 {need:.1f}GB 必要 / 空き {free:.1f}GB）。")
            st["message"] = f"ダウンロード中: {name}"
            files[key] = str(_download(repo, path, dest, token, st, gb))
        needs = entry.get("needs") or {}
        for eng in needs.get("engines", []):
            if st.get("cancel"):
                raise Cancelled
            st["message"] = f"追加の部品を準備中: {eng}"
            # (an engine with an env of its own is told the state, whose message then says what it installs)
            install_engine(eng, st) if (_lockfile()["engines"].get(eng) or {}).get("env_lock") else install_engine(eng)
        if st.get("cancel"):
            raise Cancelled
        if needs.get("tokenizers"):
            st["message"] = "学習用のトークナイザーを取得中"
            fetch_tokenizers(needs["tokenizers"])
        if entry.get("addon"):   # not a model: the files are found in their folders when they are used
            _addon_hit.pop(entry["id"], None)
            from .models import library
            library.forget_refs()   # the adapter just fetched is found at the next look
            st.update(state="done", message="完了")
            bus.publish("download", id=entry["id"], state=st["state"])
            return
        if "te" not in files and files.get("train_te"):   # training files alone: generation uses the bf16 encoder too
            files["te"] = files["train_te"]
        m = installed(entry)
        if not m and entry.get("merge"):
            # add the files to a model of the same kind the user already has (e.g. the generation-only one)
            m = next((x for x in registry.list() if x.get("variant") == entry["variant"]), None)
            if m:
                keep = {k: p for k, p in m["files"].items() if k == "te" and k in files and "train_te" in files}
                registry.update(m["id"], files={**m["files"], **files, **keep})
        if not m:
            m = registry.add(entry["name"], entry["variant"], files)
        st.update(state="done", model_id=m["id"], message="完了")
    except Cancelled:
        st.update(state="cancelled", message="キャンセルしました")
    except NeedLogin:
        st.update(state="failed", message="失敗",
                  error="このモデルは Hugging Face でのログインと利用条件への同意が必要です。モデルのページで同意し、アクセストークンを入力してください。")
    except Exception as e:   # the real reason, as it is (a git / pip error is not a login problem)
        st.update(state="failed", error=str(e), message="失敗")
    bus.publish("download", id=entry["id"], state=st["state"])


def catalog_view() -> list[dict]:
    out = []
    models = registry.list()   # once for all entries (it looks at every file of every model)
    for c in CATALOG:
        m = installed(c, models)
        if m and not all(engine_ready(e) for e in (c.get("needs") or {}).get("engines", [])):
            m = None   # an engine pin moved on (e.g. the Qwen-Image-2.1 trainer): "追加する" again updates it
        rec = {k: recommend(c, k) for k in c.get("choices", {})}
        files = resolve_files(c, rec)
        out.append({**c, "files": files, "size_gb": round(sum(f[2] for f in files.values()), 1), "recommended": rec,
                    "installed_model": m["id"] if m else None, "dl": _state.get(c["id"]),
                    "train": trainable(c["variant"]) if c.get("variant") else False,
                    # what worked with it on this PC (an add-on to a model has no record of its own)
                    "checked": (m.get("checked") or {}) if m and not (c.get("merge") or c.get("addon")) else None})
    return out


# ------------------------------------------------------------------ ComfyUI speedup packages (Triton + SageAttention)
_speedup_lock = threading.Lock()
_speedup: dict = {"state": "idle", "message": "", "error": None}
COMFY_TRITON_PIN = "triton-windows==3.4.0.post21"
# the version tested with envs/comfy (torch 2.8.0+cu128, Python 3.11); a wheel only, never built from source
COMFY_SAGE_PIN = "sageattention==1.0.6"


def speedup_state() -> dict:
    from .evaluate import attention_installed
    with _speedup_lock:
        st = dict(_speedup)
    st["installed"] = attention_installed()
    return st


def start_comfy_speedup(include_sage: bool = True) -> dict:
    """Install triton-windows (for torch.compile / Inductor) and optionally sageattention into envs/comfy."""
    from .evaluate import comfy
    from .gpu import gpu
    if not config.COMFY_PYTHON.exists():
        raise RuntimeError("ComfyUI の環境（envs\\comfy）が見つかりません。先に setup.bat を実行してください。")
    if gpu.owner is not None:
        raise RuntimeError(f"現在「{gpu.owner}」が実行中のため導入できません。終わってから実行してください。")
    with _speedup_lock:
        if _speedup.get("state") == "running":
            return speedup_state()
        _speedup.update(state="running", message="ComfyUI を停止して導入を準備しています…", error=None, started=time.time())
    bus.publish("download", id="comfy_speedup", state="running")

    def run():
        try:
            comfy.stop()
            py = str(config.COMFY_PYTHON)
            uv = _uv()
            env = _uv_env()

            def pip_install(*pkgs: str, only_binary: bool = False):
                cmd = [uv, "pip", "install", "--python", py]
                if only_binary:
                    cmd += ["--only-binary", ":all:"]
                cmd += list(pkgs)
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   env=env, cwd=str(config.ROOT),
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                return r

            with _speedup_lock:
                _speedup["message"] = "triton-windows を導入しています（torch.compile / SageAttention 用）…"
            r = pip_install(COMFY_TRITON_PIN)
            if r.returncode != 0:
                raise RuntimeError(f"triton-windows の導入に失敗しました: {(r.stderr or r.stdout)[-600:]}")

            if include_sage:
                with _speedup_lock:
                    _speedup["message"] = "sageattention を導入しています…"
                r2 = pip_install(COMFY_SAGE_PIN, only_binary=True)
                if r2.returncode != 0:
                    tail = (r2.stderr or r2.stdout)[-500:]
                    raise RuntimeError(
                        "triton-windows は導入できましたが、sageattention の自動導入に失敗しました"
                        "（Windows 向けビルド済み wheel がない環境では、PyTorch/CUDA に合う wheel を別途入れる必要があります）: "
                        + tail
                    )
            with _speedup_lock:
                _speedup.update(state="done", message="導入が完了しました。次回の生成から使えます。", error=None)
        except Exception as e:
            with _speedup_lock:
                _speedup.update(state="failed", message="失敗", error=str(e))
        bus.publish("download", id="comfy_speedup", state=_speedup["state"])

    threading.Thread(target=run, daemon=True, name="comfy-speedup").start()
    return speedup_state()
