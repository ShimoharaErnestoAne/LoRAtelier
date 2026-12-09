"""Staged analysis pipeline.

Stage 1 (fast, CPU, in-process thread pool): decode, facts, hashes, thumbnail -> UI immediately.
Stage 2 (AI, resident worker process on the GPU): tags, people, identity features, embeddings.
Stage 3 (captions): tag captions are built in-process; natural-language captions go to the VLM.

Results are cached by (file sha, crop, analyzer version) so identical material is never
re-analysed, and the cache key changes whenever the analyzer or preprocessing changes.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import queue
import subprocess
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from . import captions, config, fastcheck
from .events import bus
from .gpu import gpu

ANALYZER_VERSION = "ai-4"   # keep in sync with worker/analysis_worker.py
WORKER_SCRIPT = config.APP_DIR / "worker" / "analysis_worker.py"
DEFAULT_TAGGER = "wd14_eva02"
ANALYSIS_TAGGERS = {
    "wd14_eva02": {"label": "WD14 EVA02-Large v3（標準・Apache-2.0）",
                   "note": "従来の既定タガー。imgutils 経由で動作します。"},
    "camie-tagger-v2": {"label": "Camie Tagger v2（約 7 万語・衣装/小物に強い・GPL-3.0）",
                        "note": "i2t と同じ models/i2t を共用します（未取得時は初回に約 789MB 取得）。"},
    "pixai-tagger-v0.9": {"label": "PixAI Tagger v0.9（新しいキャラに強い・Apache-2.0）",
                          "note": "i2t と同じ models/i2t を共用します（未取得時は初回に約 1.27GB 取得）。"},
}


def current_tagger() -> str:
    t = config.settings().get("analysis_tagger") or DEFAULT_TAGGER
    return t if t in ANALYSIS_TAGGERS else DEFAULT_TAGGER


def set_tagger(name: str) -> str:
    if name not in ANALYSIS_TAGGERS:
        raise ValueError(f"未知のタガーです: {name}")
    config.settings().set("analysis_tagger", name)
    return name


_tagger_lock = threading.Lock()


def _key_tagger(key: str) -> str:
    parts = key.split(":")
    return parts[3] if len(parts) > 3 else DEFAULT_TAGGER


def project_tagger(project) -> str:
    """The tagger of this project's analyses: fixed at its first analysis, so the tags of all its images come from
    one model and one threshold (images added after the setting was changed would otherwise be tagged differently
    from the rest of the same training set).  The setting chooses it for projects not analysed yet; a project
    analysed before this was recorded keeps the tagger most of its images were analysed with."""
    with _tagger_lock:
        t = project.meta("analysis_tagger")
        if t in ANALYSIS_TAGGERS:
            return t
        seen: dict[str, int] = {}
        for r in project.q("SELECT ai_key FROM images WHERE ai_key IS NOT NULL AND ai_key != ''"):
            k = _key_tagger(r["ai_key"])
            seen[k] = seen.get(k, 0) + 1
        t = max(seen, key=seen.get) if seen else current_tagger()
        if t not in ANALYSIS_TAGGERS:
            t = DEFAULT_TAGGER
        project.set_meta(analysis_tagger=t)
        return t


def ai_key(sha: str, crop, tagger: str | None = None) -> str:
    c = "full" if not crop else "-".join(str(int(v)) for v in crop)
    t = current_tagger() if tagger is None else tagger
    base = f"{ANALYZER_VERSION}:{sha[:24]}:{c}"
    return base if not t or t == DEFAULT_TAGGER else f"{base}:{t}"


def _cache_path(key: str) -> Path:
    return config.ANALYSIS_CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def cache_get(key: str):
    p = _cache_path(key)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def cache_put(key: str, value) -> None:
    # compact: an analysis holds a few thousand numbers, and one per indented line doubles the file
    config.atomic_write_text(_cache_path(key), json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _other_image(old_key: str | None, new_key: str) -> bool:
    """The analysis is of another picture (file, crop, or tagger), not only of a newer analyzer: the caption is made again."""
    if not old_key:
        return False
    op, np_ = old_key.split(":"), new_key.split(":")
    return op[1:3] != np_[1:3] or op[3:] != np_[3:]


def _policy(meta: dict, trigger: str | None = None) -> str:
    """The caption policy key of the project (what the VLM is told to write); `trigger` overrides the project's."""
    return captions.policy_key(meta["kind"], meta.get("outfit_mode", "include"), captions.project_style(meta),
                               meta["trigger"] if trigger is None else trigger, meta.get("concept_words") or [],
                               captions.concept_target(meta))


def _cap_ckey(policy: str, img: dict) -> str:
    """Cache key of the VLM caption written for this picture (file and crop) under `policy`."""
    return f"cap:{policy}:{img['sha'][:24]}:{img.get('crop')}"


def _cap_cached(policy: str, img: dict, meta: dict) -> dict | None:
    """The VLM caption cached for this picture under `policy`, unless it says nothing (older versions cached the
    bare trigger when the VLM answered with nothing; such an entry is written again instead of used)."""
    c = cache_get(_cap_ckey(policy, img))
    if not isinstance(c, dict) or captions.nl_blank(c.get("text"), meta["kind"], meta["trigger"]):
        return None
    return c


def _cap_failed(project, image_id: int, reason: str | None) -> None:
    """A caption that could not be made: the state, and why.  The reason is kept in ai_error (empty otherwise once
    the analysis itself is done) and shown with the image's checks (judge.check_image)."""
    project.set_fields(image_id, caption_status="failed", ai_error=reason or None)


def _cap_made(project, img: dict) -> None:
    """The reason of an earlier failed caption (see _cap_failed) goes when the caption is made."""
    if img.get("ai_error") and img.get("ai_status") == "done":
        project.set_fields(img["id"], ai_error=None)


def _mono(meta: dict, img: dict) -> bool:
    return meta["kind"] != "style" and captions.is_monochrome(img)


def _no_caption(img) -> dict:
    """A failed analysis makes no caption; an image waiting for one would show "being made" forever."""
    return {"caption_status": "skipped"} if img and img.get("caption_status") in ("pending", "running") else {}


LOAD_LIMIT_S = 2 * 3600   # a worker call may wait this long for a model download / load
GPU_RETRY_S = 300         # a worker analysing on the CPU because CUDA failed tries the GPU again after this
GPU_CAPTION_RETRIES = 3   # a caption that failed because the GPU was unusable is queued again this often, not for ever

class WorkerClient:
    """Owns the analysis worker process.  Restarts it on crash, at most 3 times per 10 min."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._pending: dict[int, Future] = {}
        self._rid = itertools.count(1)
        self._restarts: list[float] = []
        self.status = "stopped"      # stopped/starting/ready/ready_cpu/loading:<model>/failed
        self.last_error = None
        self.gpu_error = None        # CUDA failed to start in the running worker: it analyses on the CPU
        self.cpu_since = None

    def available(self) -> bool:
        return config.ANALYSIS_PYTHON.exists() and WORKER_SCRIPT.exists()

    def _start(self):
        now = time.time()
        self._restarts = [t for t in self._restarts if now - t < 600]
        if len(self._restarts) >= 3:
            self.status = "failed"
            raise RuntimeError("解析ワーカーが繰り返し停止したため、自動再起動を止めました。技術ログを確認してください。")
        self._restarts.append(now)
        log = open(config.DATA_DIR / "analysis_worker.log", "ab")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        try:
            self.proc = subprocess.Popen([str(config.ANALYSIS_PYTHON), "-u", str(WORKER_SCRIPT)], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=log, env=env, creationflags=flags,
                                         cwd=str(config.DATA_DIR))
        finally:
            log.close()   # the worker has its own handle
        self.status = "starting"
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True, name="worker-reader").start()

    def _reader(self, proc):
        for raw in proc.stdout:
            try:
                msg = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(msg, dict):
                continue   # a library printed a bare number or list: not a message (and must not end this thread)
            if "event" in msg:
                ev = msg["event"]
                if ev == "ready":
                    if msg.get("version") not in (None, ANALYZER_VERSION):   # the two constants must be bumped together
                        self.last_error = (f"解析ワーカーの版 ({msg.get('version')}) がアプリの版 ({ANALYZER_VERSION}) と"
                                           "合いません。アプリを更新し直してください。")
                        try:
                            with open(config.DATA_DIR / "analysis_worker.log", "a", encoding="utf-8") as f:
                                f.write(f"version mismatch: worker {msg.get('version')} / app {ANALYZER_VERSION}\n")
                        except OSError:
                            pass
                    self.gpu_error = msg.get("gpu_error")
                    self.cpu_since = time.time() if self.gpu_error else None
                self.status = (("ready_cpu" if self.gpu_error else "ready") if ev in ("ready", "loaded")
                               else f"loading:{msg.get('model')}")
                bus.publish("worker", status=self.status)
                continue
            fut = self._pending.pop(msg.get("rid"), None)
            if fut is not None:
                if self.status.startswith("loading"):
                    self.status = "ready_cpu" if self.gpu_error else "ready"
                    bus.publish("worker", status=self.status)
                fut.set_result(msg)
        # process ended
        if self.proc is proc:
            self.status = "stopped"
        for rid, fut in list(self._pending.items()):
            if getattr(fut, "proc", proc) is proc:   # requests sent to a newer process are not failed
                self._pending.pop(rid, None)
                fut.set_result({"ok": False, "error": "解析ワーカーが終了しました"})

    def call(self, op: str, timeout: float = 900, **kw) -> dict:
        with self._lock:
            # (not for "release": that only frees memory - starting a new process for it would be the opposite)
            if (self.cpu_since and time.time() - self.cpu_since > GPU_RETRY_S and not self._pending
                    and op != "release" and self.proc is not None and self.proc.poll() is None):
                self._quit_locked()   # a GPU broken by a sleep or a driver reset often works again: try it
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            rid = next(self._rid)
            fut: Future = Future()
            fut.proc = self.proc
            self._pending[rid] = fut
            try:
                self.proc.stdin.write((json.dumps({"op": op, "rid": rid, **kw}, ensure_ascii=False) + "\n").encode("utf-8"))
                self.proc.stdin.flush()
            except OSError as e:
                self._pending.pop(rid, None)
                return {"ok": False, "error": f"解析ワーカーへ送信できません: {e}"}
        # a model loading for the first time is downloaded first (the caption VLM is several GB): the time limit
        # counts from when loading ends, up to LOAD_LIMIT_S
        deadline, load_end = time.time() + timeout, time.time() + LOAD_LIMIT_S
        while True:
            try:
                return fut.result(timeout=max(0.1, min(5.0, deadline - time.time())))
            except TimeoutError:
                now = time.time()
                if self.status.startswith("loading") and now < load_end:
                    deadline = max(deadline, now + timeout)
                elif now >= deadline and any(r < rid for r in list(self._pending)):
                    # the worker answers one request at a time: this one has not started yet (an earlier one,
                    # e.g. a caption batch, is still running and has its own limit), so it is not stuck
                    deadline = now + timeout
                elif now >= deadline:
                    self._pending.pop(rid, None)
                    self.kill()
                    return {"ok": False, "error": "解析がタイムアウトしました"}

    def release_vram(self):
        """Before training: end the worker process so that *all* VRAM (torch + every cached
        ONNX session) is returned.  It restarts lazily on the next request; this planned
        restart does not count toward the crash-restart limit."""
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                return
            self._quit_locked()
        bus.publish("worker", status=self.status)

    def _quit_locked(self):
        proc = self.proc
        try:
            proc.stdin.write(b'{"op":"quit","rid":0}\n')
            proc.stdin.flush()
            proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            from .training import kill_tree
            kill_tree(proc.pid)
        self.proc = None
        self.status = "stopped"
        self.gpu_error = self.cpu_since = None
        if self._restarts:
            self._restarts.pop()  # the next start is planned, not a crash recovery

    def unload(self):
        """Before a job that only needs some VRAM (ComfyUI generation): unload the models but keep the process.
        Starting it again (torch, CUDA, ONNX runtime) takes much longer than reloading the models."""
        if self.proc is None or self.proc.poll() is not None:
            return
        if not self.call("release", timeout=60).get("ok"):
            self.release_vram()

    def kill(self):
        if self.proc is not None and self.proc.poll() is None:
            from .training import kill_tree
            kill_tree(self.proc.pid)  # venv launcher + child interpreter


worker = WorkerClient()


WORKER_TASKS = ("生成候補のそろい具合の確認",)   # GPU task labels (server.py) that use this worker themselves


def _release_worker_vram():
    from .evaluate import comfy_user
    if gpu.owner in WORKER_TASKS:
        return
    if comfy_user(gpu.owner):
        worker.unload()
    else:   # training: every MB of VRAM, so the process ends
        worker.release_vram()


gpu.on_exclusive(_release_worker_vram)


def _stamp(f: Path) -> list:
    st = f.stat()
    return [st.st_size, st.st_mtime_ns]


def _stamp_ok(cached: dict, f: Path) -> bool:
    """A mask cache entry still describes the file (older entries have no stamp and are trusted as before)."""
    return "file" not in cached or cached["file"] == _stamp(f)


CAPTION_BATCH = 8   # images per VLM call; the worker halves the batch when the GPU runs out of memory


class Analyzer:
    """Queues per project.  AI requests are processed one at a time on the GPU, highest priority
    first (e.g. the image the user is looking at)."""
    _multi_cache: tuple[float, list] = (0.0, [])   # (when, settings of the multi-character projects)
    _taken: list = []   # items taken out of the queue that wait for the GPU, not `current` yet (always replaced, never changed in place)

    def __init__(self, projects):
        self.projects = projects
        self.fast_pool = ThreadPoolExecutor(max_workers=max(2, min(4, (os.cpu_count() or 4) // 3)),
                                            thread_name_prefix="fastcheck")
        self.q: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = itertools.count()
        self._queued: set[tuple] = set()
        self._forced: set[tuple] = set()   # (project, image) to analyse again without the cache
        self._captioning: dict[tuple, str] = {}   # (project, image) -> caption key being written by the VLM now
        self._qlock = threading.Lock()
        self.current: tuple | None = None
        threading.Thread(target=self._dispatch_loop, daemon=True, name="ai-dispatch").start()

    # ---------------------------------------------------------------- stage 1
    def submit_fast(self, project, image_id: int, redo_ai: bool = False):
        self.fast_pool.submit(self._fast, project, image_id, redo_ai)

    def refresh_outdated(self, project) -> int:
        """Images an older version of the mechanical check read wrongly (fastcheck.outdated: only the ones the
        change concerns, not every image) are checked again, and analysed and captioned again from the corrected
        reading (captions edited by hand stay).  Returns how many were queued."""
        n = 0
        for r in project.q("SELECT id, fast FROM images WHERE removed=0 AND fast_status='done' AND fast IS NOT NULL"):
            try:
                old = fastcheck.outdated(json.loads(r["fast"]))
            except (TypeError, ValueError):
                continue
            if old:
                self.submit_fast(project, r["id"], redo_ai=True)
                n += 1
        return n

    def _fast(self, project, image_id, redo_ai: bool = False):
        img = project.image(image_id)
        if img is None:
            return
        try:
            facts = fastcheck.analyze(project.source_path(img), project.thumbs / f"{image_id}.webp")
        except Exception as e:  # never leave an image looking "fine" because the check crashed
            facts = {"ok": False, "error": f"確認処理で例外: {type(e).__name__}: {e}"}
        fields = {"fast": facts, "fast_status": "done" if facts.get("ok") else "failed"}
        if facts.get("ok"):
            fields.update(width=facts["width"], height=facts["height"])
        else:
            fields.update(ai_status="skipped", caption_status="skipped")
        project.set_fields(image_id, **fields)
        bus.image_changed(project.id, image_id)
        if facts.get("ok"):
            self.submit_ai(project, image_id, force=redo_ai, recaption=redo_ai)

    def _recaption(self) -> set:
        """(project, image) whose caption is written again after the forced analysis (the picture is read anew)."""
        return self.__dict__.setdefault("_recap", set())

    # ---------------------------------------------------------------- stage 2/3
    def submit_ai(self, project, image_id: int, priority: int = 5, force: bool = False, recaption: bool = False):
        img = project.image(image_id)
        if img is None or img["fast_status"] != "done":
            return
        if force and recaption:
            with self._qlock:
                self._recaption().add((project.id, image_id))
        key = ai_key(img["sha"], img.get("crop"), tagger=project_tagger(project))
        if not force and img.get("ai_key") == key and img["ai_status"] == "done":
            self.ensure_caption(project, image_id)
            self.ensure_mask(project, image_id)
            return
        cached = None if force else cache_get(key)
        if cached is not None:
            project.set_fields(image_id, ai=cached, ai_key=key, ai_status="done", ai_error=None)
            bus.image_changed(project.id, image_id)
            self.ensure_caption(project, image_id, force=_other_image(img.get("ai_key"), key))
            self.ensure_mask(project, image_id)
            self.after_ai(project)
            return
        project.set_fields(image_id, ai_status="pending")
        if force:
            with self._qlock:
                self._forced.add((project.id, image_id))
        self._enqueue(priority, ("analyze", project.id, image_id))

    def _enqueue(self, priority, item):
        with self._qlock:
            if item in self._queued:
                if priority < 5:  # re-prioritise: push again with better priority; stale copy is skipped
                    self.q.put((priority, next(self._seq), item))
                return
            self._queued.add(item)
            self.q.put((priority, next(self._seq), item))

    def forget_project(self, pid: str, wait: float = 60):
        """Drop a project's queued work and wait until the image being processed (if it is theirs) is done."""
        with self._qlock:
            self._queued = {it for it in self._queued if it[1] != pid}
            self._taken = [it for it in self._taken if it[1] != pid]   # dropped when its turn comes (_dispatch_one)
        end = time.time() + wait
        while self.current and self.current[1] == pid and time.time() < end:
            time.sleep(0.1)

    def prioritize(self, project, image_ids):
        for i in image_ids:
            img = project.image(i)
            if img and img["ai_status"] == "pending":
                self._enqueue(1, ("analyze", project.id, i))

    @staticmethod
    def _caption_plan(meta: dict, img: dict) -> tuple[str, str, str | None]:
        """How this image's auto caption is made now: ("now", key, text) when it can be made at once (tags,
        or the shot of generated material), ("vlm", key, None) when the VLM has to write it."""
        style = captions.project_style(meta)
        kind, outfit, trig = meta["kind"], meta.get("outfit_mode", "include"), meta["trigger"]
        concept = meta.get("concept_words") or []
        key = _policy(meta)
        mono = _mono(meta, img)
        mode = meta.get("caption_mode") or captions.default_caption_mode(meta)
        text = None
        if style == "tags":
            key += captions.TAG_RULES
            text = captions.tag_caption(img["ai"], kind, outfit, trig, concept)
        elif mode == "tags":
            key += ":t" + captions.TAG_RULES
            text = captions.tag_sentence(img["ai"], kind, outfit, trig, concept)
        elif mode == "gen" and (img.get("gen") or {}).get("shot"):
            from .generate import gen_caption
            text = gen_caption(img["gen"]["shot"], kind, outfit, trig, captions.clothing_tags(img["ai"]))
            if text:
                key += ":g" + captions.TAG_RULES
        if text is None:
            return "vlm", key + (":mono" if mono else ""), None
        if mono:
            text = captions.mark_monochrome(text, kind, style)
        return "now", key + (":mono" if mono else ""), text

    def ensure_caption(self, project, image_id: int, force: bool = False):
        meta = project.get_meta()
        img = project.image(image_id)
        if img is None or not img.get("ai"):
            return
        how, img_key, text = self._caption_plan(meta, img)
        if not force and img.get("caption_key") == img_key and img["caption_status"] == "done":
            return
        if how == "now":
            project.set_auto_caption(image_id, text, img_key)
            _cap_made(project, img)
            bus.image_changed(project.id, image_id)
            return
        if not force and self._inflight().get((project.id, image_id)) == img_key:
            return   # the VLM is writing exactly this caption right now: its result is applied when it comes
        cached = _cap_cached(_policy(meta), img, meta)
        if cached is not None:
            text = (captions.mark_monochrome(cached["text"], meta["kind"], captions.project_style(meta))
                    if _mono(meta, img) else cached["text"])
            project.set_auto_caption(image_id, text, img_key)
            _cap_made(project, img)
            bus.image_changed(project.id, image_id)
            return
        project.set_fields(image_id, caption_status="pending")
        self._enqueue(7, ("caption", project.id, image_id))

    def _inflight(self) -> dict:
        """(project, image) -> caption key the VLM is writing right now (set while a caption batch runs)."""
        return self.__dict__.setdefault("_captioning", {})

    def _gpu_tries(self) -> dict:
        """(project, image) -> how often its caption was queued again because the GPU was unusable."""
        return self.__dict__.setdefault("_gpu_retries", {})

    def _captions_again(self, pid: str, image_ids: list[int], after: float = GPU_RETRY_S + 15):
        """Captions that failed because the worker's GPU was unusable (after a sleep, a driver reset): the worker
        tries the GPU again GPU_RETRY_S after it failed (WorkerClient.call), so they are queued again then."""
        tries = self._gpu_tries()
        for i in image_ids:
            tries[(pid, i)] = tries.get((pid, i), 0) + 1

        def run():
            try:
                project = self.projects.get(pid)
            except KeyError:
                return   # deleted or being moved meanwhile
            for i in image_ids:
                img = project.image(i)
                if img and not img["removed"] and img["caption_status"] == "failed":
                    self.ensure_caption(project, i, force=True)
        t = threading.Timer(after, run)
        t.daemon = True
        t.start()

    def carry_trigger(self, project, old_meta: dict):
        """After only the trigger changed: the VLM captions written for the old trigger are kept with the word
        replaced, instead of writing every caption again (the instructions differ only in that name)."""
        meta = project.get_meta()
        old, new = old_meta.get("trigger") or "", meta["trigger"]
        same = ("kind", "outfit_mode", "model_id", "concept_words", "concept_target", "caption_mode")
        if not old or old == new or any(old_meta.get(k) != meta.get(k) for k in same):
            return
        style = captions.project_style(meta)
        if style == "tags":
            return
        k_old, k_new = _policy(meta, old), _policy(meta, new)
        for img in project.images():
            if cache_get(_cap_ckey(k_new, img)) is None:
                prev = cache_get(_cap_ckey(k_old, img))
                if prev is not None:
                    cache_put(_cap_ckey(k_new, img), {"text": captions.replace_trigger(prev["text"], old, new)})

    # ---------------------------------------------------------------- masks (masked training, masks.py)
    def ensure_mask(self, project, image_id: int, mode: str | None = None, force: bool = False):
        """Queue the image's mask when the project trains with masks (or for `mode`, e.g. a multi-character
        project asking for its members' images).  Needs the AI analysis (photo or illustration)."""
        from . import masks
        if mode is None:
            mode = self.mask_mode(project)
            if not mode:
                return
        img = project.image(image_id)
        if img is None or img["removed"] or not img.get("ai"):
            return
        item = (f"mask:{mode}", project.id, image_id)
        # pending / running left over from before a restart are queued again
        if not force and (masks.state(img, mode)["status"] in ("done", "none", "failed") or item in self._queued
                          or self.current == item):
            return
        self._set_mask(project, img, mode, {"status": "pending"})
        if force:
            with self._qlock:
                self._forced.add((project.id, image_id, mode))
        self._enqueue(8, item)

    def mask_mode(self, project) -> str | None:
        """The mask mode the project's images need: its own, or for a character project, that of a multi-character
        project it is a member of (images added to a member later are masked too)."""
        from . import masks, multichar
        from .models import registry
        meta = project.get_meta()
        mode = masks.active(meta, (registry.get(meta.get("model_id") or "") or {}).get("family"))
        if mode or meta.get("kind") != "character" or multichar.is_multi(meta):
            return mode
        for pm in self._multi_metas():
            if project.id in multichar.member_ids(pm):
                mode = masks.active(pm, (registry.get(pm.get("model_id") or "") or {}).get("family"))
                if mode:
                    return mode
        return None

    def _multi_metas(self) -> list[dict]:
        """Settings of the multi-character projects (looked up again after a few seconds: asked once per image)."""
        from . import multichar
        now = time.time()
        if now - self._multi_cache[0] < 5:
            return self._multi_cache[1]
        out = []
        for d in self.projects.folders():
            try:
                m = self.projects.get(d.name).get_meta()
            except Exception:   # a project being deleted or a broken one: not a member's owner
                continue
            if multichar.is_multi(m):
                out.append(m)
        self._multi_cache = (now, out)
        return out

    @staticmethod
    def _set_mask(project, img, mode, st):
        from .masks import MASK_VERSION
        cur = dict(img.get("mask") or {})
        cur[mode] = {**st, "version": MASK_VERSION}
        project.set_fields(img["id"], mask=cur)
        bus.image_changed(project.id, img["id"])

    def _do_mask(self, project, image_id, mode):
        from . import masks
        img = project.image(image_id)
        if img is None or img["removed"] or not img.get("ai"):
            return
        crop = masks.crop_of(img, mode)
        out = masks.mask_file(img["sha"], mode, crop)
        ckey = (f"mask:{masks.MASK_VERSION}:{mode}:{img['sha'][:24]}:{(img['ai'].get('domain') or {}).get('label')}"
                + masks.crop_tag(crop))
        with self._qlock:
            forced = (project.id, image_id, mode) in self._forced
            self._forced.discard((project.id, image_id, mode))
        cached = None if forced else cache_get(ckey)
        if cached is not None and (cached.get("status") != "done" or (out.exists() and _stamp_ok(cached, out))):
            # the same file (and crop) was masked before
            self._set_mask(project, img, mode, {**cached, "crop": crop})
            return
        self._set_mask(project, img, mode, {"status": "running", "crop": crop})
        out.parent.mkdir(parents=True, exist_ok=True)
        res = worker.call("mask", path=str(project.source_path(img)), mode=mode, crop=crop,
                          domain=((img["ai"].get("domain") or {}).get("label")), out=str(out), timeout=600)
        img = project.image(image_id) or img
        if res.get("ok"):
            # the file is shared by every analysis of this picture (the cache key also has the domain): the entry
            # remembers which version of the file it describes
            cache_put(ckey, {**res["result"], **({"file": _stamp(out)} if out.exists() else {})})
            self._set_mask(project, img, mode, {**res["result"], "crop": crop})
        else:
            self._set_mask(project, img, mode, {"status": "failed", "error": res.get("error"), "crop": crop})
        if masks.crop_of(img, mode) != crop and not img["removed"]:
            # cropped again meanwhile (ensure_mask skipped it: this item was running): a mask for the new crop
            self._set_mask(project, img, mode, {"status": "pending", "crop": masks.crop_of(img, mode)})
            self._enqueue(8, (f"mask:{mode}", project.id, image_id))

    def queue_size(self) -> int:
        # the priority queue may hold stale duplicates after re-prioritisation; count real pending items.
        # Items taken out that still wait for the GPU (training / generation runs) are not done either
        with self._qlock:
            return len(self._queued) + len(self._taken)

    def has_work(self, pid: str) -> bool:
        """Work of this project is queued, waits for the GPU or is being done."""
        with self._qlock:
            cur = self.current
            return (any(it[1] == pid for it in self._queued) or any(it[1] == pid for it in self._taken)
                    or bool(cur and cur[1] == pid))

    def _more_captions(self, pid: str) -> list[int]:
        """Further queued captions of the same project, taken out of the queue to be written in one batch."""
        with self.q.mutex:
            waiting = sorted(self.q.queue)
        out = []
        with self._qlock:
            for _p, _s, it in waiting:
                if len(out) >= CAPTION_BATCH - 1:
                    break
                if it[0] == "caption" and it[1] == pid and it in self._queued:
                    self._queued.discard(it)   # its heap entry is skipped as stale later
                    out.append(it[2])
        return out

    def _dispatch_loop(self):
        while True:
            prio, _seq, item = self.q.get()
            with self._qlock:
                if item not in self._queued:
                    continue  # stale duplicate entry
                self._queued.discard(item)
            op, pid, image_id = item
            if op == "caption":
                image_id = [image_id] + self._more_captions(pid)
            with self._qlock:
                self._taken = [(op, pid, i) for i in image_id] if op == "caption" else [item]
            try:
                self._dispatch_one(op, pid, image_id, item)
            except Exception as e:   # one bad item must not stop the queue for the rest of the session
                # RuntimeError carries a message for the user (e.g. the worker stopped restarting)
                self._mark_failed(op, pid, image_id, str(e) if isinstance(e, RuntimeError) else
                                  f"解析中にエラーが起きました: {type(e).__name__}: {e}")
            finally:
                with self._qlock:
                    self._taken = []

    def _mark_failed(self, op, pid, image_id, message):
        try:
            project = self.projects.get(pid)
            if op == "analyze":
                project.set_fields(image_id, ai_status="failed", ai_error=message, **_no_caption(project.image(image_id)))
                bus.image_changed(pid, image_id)
            elif op.startswith("mask:"):
                img = project.image(image_id)
                if img:
                    self._set_mask(project, img, op.split(":", 1)[1], {"status": "failed", "error": message})
            else:
                for i in image_id:
                    # only the ones still waiting: part of the batch may already have its caption (cache, tags)
                    if (project.image(i) or {}).get("caption_status") in ("pending", "running"):
                        _cap_failed(project, i, message)
                        bus.image_changed(pid, i)
        except Exception:
            pass   # the project is gone, or the database cannot be written either

    def _project(self, op, pid, image_id, item):
        """The project of a queue item, or None when it is gone (deleted) or being moved (queued again for later)."""
        try:
            return self.projects.get(pid)
        except KeyError as e:
            from .store import ProjectMoving
            if isinstance(e, ProjectMoving):   # being moved to another place: do it once the move is over
                items = [(op, pid, i) for i in image_id] if op == "caption" else [item]   # a caption batch: all of it
                threading.Timer(10, lambda: [self._enqueue(5, it) for it in items]).start()
            return None

    def _dispatch_one(self, op, pid, image_id, item):
        project = self._project(op, pid, image_id, item)
        if project is None:
            return
        if not worker.available():
            if op.startswith("mask:"):
                self._mark_failed(op, pid, image_id, "解析環境が未導入です（初回セットアップを実行してください）")
                return
            msg = "解析環境が未導入です（初回セットアップを実行してください）"
            if op == "analyze":
                project.set_fields(image_id, ai_status="failed", ai_error=msg, **_no_caption(project.image(image_id)))
                bus.image_changed(pid, image_id)
            else:   # captions: the analysis itself is fine
                self._mark_failed(op, pid, image_id, msg)
            return
        waited = not gpu.begin_analysis(timeout=0)
        if waited:
            bus.publish("analysis", state="paused", reason=gpu.owner)
            gpu.begin_analysis()
        # from here the GPU counts as used by the analysis: given back whatever happens (an error while the project
        # is opened again would otherwise keep training and generation waiting for the rest of the session)
        try:
            if waited:
                bus.publish("analysis", state="running")
                # the wait may have been a whole training run: the project may have been deleted or moved meanwhile
                with self._qlock:
                    dropped = not self._taken
                project = None if dropped else self._project(op, pid, image_id, item)
                if project is None:
                    return
            with self._qlock:
                self.current = item
                self._taken = []
            if op == "analyze":
                self._do_analyze(project, image_id)
            elif op.startswith("mask:"):
                self._do_mask(project, image_id, op.split(":", 1)[1])
            else:
                self._do_captions(project, image_id)
        finally:
            self.current = None
            gpu.end_analysis()
            bus.publish("analysis", state="running", queue=self.queue_size())

    def _do_analyze(self, project, image_id):
        img = project.image(image_id)
        if img is None or img["removed"]:
            return
        tagger = project_tagger(project)
        key = ai_key(img["sha"], img.get("crop"), tagger=tagger)
        recaption = _other_image(img.get("ai_key"), key)
        with self._qlock:
            forced = (project.id, image_id) in self._forced
            self._forced.discard((project.id, image_id))
            reread = forced and (project.id, image_id) in self._recaption()
            self._recaption().discard((project.id, image_id))
        if reread:   # the caption cached for this picture was written from the old reading of the file
            recaption = True
            try:
                _cache_path(_cap_ckey(_policy(project.get_meta()), img)).unlink(missing_ok=True)
            except OSError:
                pass
        # the same file (e.g. added twice) may have been analysed while this one was queued
        cached = None if forced else cache_get(key)
        if cached is not None:
            project.set_fields(image_id, ai=cached, ai_key=key, ai_status="done", ai_error=None)
            bus.image_changed(project.id, image_id)
            self.ensure_caption(project, image_id, force=recaption)
            self.ensure_mask(project, image_id)
            self.after_ai(project)
            return
        project.set_fields(image_id, ai_status="running")
        bus.image_changed(project.id, image_id)
        extra_kw = {}
        if tagger != DEFAULT_TAGGER:
            from . import i2tlink
            extra_kw = {"tagger": tagger, "i2t_dir": str(i2tlink.I2T_DIR), "models_dir": str(i2tlink.models_dir())}
        res = worker.call("analyze", path=str(project.source_path(img)), crop=img.get("crop"), **extra_kw)
        if res.get("ok"):   # valid for this file and crop even if the image was cropped again meanwhile (undo)
            cache_put(key, res["result"])
        cur = project.image(image_id)
        if cur is None or ai_key(cur["sha"], cur.get("crop"), tagger=tagger) != key:
            return  # crop changed meanwhile; a new request has been queued
        if res.get("ok"):
            project.set_fields(image_id, ai=res["result"], ai_key=key, ai_status="done", ai_error=None)
            bus.image_changed(project.id, image_id)
            self.ensure_caption(project, image_id, force=recaption)
            self.ensure_mask(project, image_id)
            self.after_ai(project)
        else:
            project.set_fields(image_id, ai_status="failed", ai_error=res.get("error"), **_no_caption(cur))
            bus.image_changed(project.id, image_id)

    def _do_captions(self, project, image_ids: list[int]):
        meta = project.get_meta()
        imgs = []
        for i in image_ids:
            img = project.image(i)
            if img is None or img["removed"] or not img.get("ai"):
                continue
            if self._caption_plan(meta, img)[0] == "now":   # the caption mode changed while it was queued
                self.ensure_caption(project, i)
                continue
            imgs.append(img)
        style = captions.project_style(meta)
        concept = meta.get("concept_words") or []
        key = _policy(meta)
        todo = []
        for img in imgs:   # written meanwhile (e.g. queued again while a batch with it was running): no VLM call
            cached = _cap_cached(key, img, meta)
            if cached is None:
                todo.append(img)
                continue
            mono = _mono(meta, img)
            text = captions.mark_monochrome(cached["text"], meta["kind"], style) if mono else cached["text"]
            project.set_auto_caption(img["id"], text, key + (":mono" if mono else ""))
            _cap_made(project, img)
            bus.image_changed(project.id, img["id"])
        imgs = todo
        if not imgs:
            return
        keys = {img["id"]: key + (":mono" if _mono(meta, img) else "") for img in imgs}
        for img in imgs:
            self._inflight()[(project.id, img["id"])] = keys[img["id"]]
            project.set_fields(img["id"], caption_status="running")
            bus.image_changed(project.id, img["id"])
        try:
            instr = captions.nl_instruction(meta["kind"], meta.get("outfit_mode", "include"), meta["trigger"], concept,
                                            captions.concept_target(meta))
            res = worker.call("captions", paths=[str(project.source_path(img)) for img in imgs],
                              crops=[img.get("crop") for img in imgs], instruction=instr, timeout=300 + 120 * len(imgs))
        finally:
            for img in imgs:
                self._inflight().pop((project.id, img["id"]), None)
        texts = (res.get("texts") or []) if res.get("ok") else []
        # the worker's GPU was unusable (it says so instead of captioning on the CPU): queued again once the worker
        # has tried the GPU again, a limited number of times per image
        tries = self._gpu_tries()
        no_gpu = not res.get("ok") and res.get("reason") == "gpu"
        again = [img["id"] for img in imgs if no_gpu and tries.get((project.id, img["id"]), 0) < GPU_CAPTION_RETRIES]
        if not res.get("ok"):
            why = res.get("error") or "説明文を作る AI から結果が返りませんでした。"
        now_meta = project.get_meta()
        for n, img in enumerate(imgs):
            cur = project.image(img["id"])
            # changed meanwhile (crop, removal, an undo that put a cached caption back, other caption settings):
            # the result is only cached
            stale = (cur is None or cur["removed"] or cur["sha"] != img["sha"] or cur.get("crop") != img.get("crop")
                     or cur["caption_status"] != "running" or not cur.get("ai")
                     or self._caption_plan(now_meta, cur)[1] != keys[img["id"]])
            raw = texts[n] if n < len(texts) else None   # None: the worker could not read that image
            text = None if raw is None else captions.finalize_nl(raw, meta["kind"], meta["trigger"])
            # an answer with nothing in it is not a caption: saved (and cached) it would be the bare trigger, for good
            if text is not None and not captions.nl_blank(text, meta["kind"], meta["trigger"]):
                cache_put(_cap_ckey(key, img), {"text": text})
                tries.pop((project.id, img["id"]), None)
                if stale:
                    continue
                if _mono(meta, img):
                    text = captions.mark_monochrome(text, meta["kind"], style)
                project.set_auto_caption(img["id"], text, keys[img["id"]])
                _cap_made(project, cur)
            elif not stale:
                if no_gpu:
                    reason = why + (f"{GPU_RETRY_S // 60} 分ほどあとに、自動でもう一度試します。" if img["id"] in again else
                                    f"自動でのやり直しは {GPU_CAPTION_RETRIES} 回までで止めました。GPU が使えるようになってから"
                                    "「説明文を作り直す」を押してください。続くときは PC を再起動してください。")
                elif not res.get("ok"):
                    reason = why
                elif raw is None:
                    reason = "説明文を作る AI が、この画像を読み込めませんでした。"
                else:
                    reason = "説明文を作る AI が、中身のない文を返しました。「説明文を作り直す」でもう一度試せます。"
                _cap_failed(project, img["id"], reason)
            bus.image_changed(project.id, img["id"])
        if again:
            self._captions_again(project.id, again)

    # ---------------------------------------------------------------- dataset-level identity
    def after_ai(self, project):
        """Debounced recomputation of character identity once analyses settle."""
        if project.meta("kind") != "character":
            return
        t = getattr(project, "_ident_timer", None)
        if t is not None:
            t.cancel()
        self._identity_later(project, 2.0)

    def _identity_later(self, project, seconds: float):
        def run():
            try:
                if self.projects.get(project.id) is project:   # not deleted or moved meanwhile
                    self.compute_identity(project)
            except KeyError:
                pass
        project._ident_timer = threading.Timer(seconds, run)
        project._ident_timer.daemon = True
        project._ident_timer.start()

    def compute_identity(self, project):
        with self._qlock:   # more of this project's images are still being analysed: the last one triggers it
            busy = any(it[0] == "analyze" and it[1] == project.id for it in self._queued)
        if busy:
            return
        imgs = [i for i in project.images() if i.get("ai") and i["ai_status"] == "done"]
        meta = project.get_meta()
        refs = [r for r in (meta.get("reference_ids") or []) if any(i["id"] == r for i in imgs)]
        anime = [i for i in imgs if i["ai"].get("ccip")]
        ident = {}
        # images the user excluded (e.g. another character that got in) do not decide what "the character" is:
        # they are still judged, but the automatic reference and the photos' centre come from the others
        out = {i["id"] for i in imgs if i.get("decision") == "exclude"}
        sig = hashlib.sha1(json.dumps([[i["id"], i["ai_key"]] for i in imgs] + [refs] + [sorted(out)]).encode()).hexdigest()
        if (meta.get("identity") or {}).get("sig") == sig:
            return
        if len(anime) >= 2:
            feats = [i["ai"]["ccip"] for i in anime]
            if not gpu.begin_analysis(timeout=0):
                # GPU busy (training / generation): tried again later, not only after the next analysis - a new
                # reference image or images analysed just before the training began would stay unjudged
                self._identity_later(project, 60)
                return
            try:
                res = worker.call("ccip_diff", feats=feats, timeout=300)   # no refs: all against all
            except RuntimeError:
                return   # the worker stopped restarting: the image list shows that already
            finally:
                gpu.end_analysis()
            if not res.get("ok"):
                # not judged is not "the same character": shown on each image, and tried again next time (no sig)
                project.set_meta(identity={"sig": None, "map": {str(i["id"]): {"method": "failed"} for i in anime}})
                bus.publish("identity", project=project.id)
                return
            if res.get("ok"):
                mat = res["matrix"]
                ids = [i["id"] for i in anime]
                auto = False
                cand = [a for a, iid in enumerate(ids) if iid not in out] or list(range(len(ids)))

                def medoid():   # the image most similar to the others, among the ones not excluded
                    return min(cand, key=lambda a: sorted(mat[a][b] for b in cand)[len(cand) // 2])
                if not refs:
                    refs = [ids[medoid()]]   # automatic reference
                    auto = True
                ref_idx = [ids.index(r) for r in refs if r in ids]
                if not ref_idx:
                    # the chosen references have no CCIP (e.g. a photo): compare with the automatic one instead
                    ref_idx = [medoid()]
                for a, iid in enumerate(ids):
                    ident[iid] = {"method": "ccip", "diff": round(min(mat[a][r] for r in ref_idx), 4)}
                project.set_meta(auto_reference=refs if auto else [])
        photos = [i for i in imgs if not i["ai"].get("ccip") and i["ai"].get("subject_embed")]
        if len(photos) >= 4:
            import numpy as np
            E = np.array([i["ai"]["subject_embed"] for i in photos])
            keep = np.array([i["id"] not in out for i in photos])
            if keep.sum() < 4:   # too few left to say what is usual: all of them, as before
                keep[:] = True
            c = E[keep].mean(0)
            c /= np.linalg.norm(c)
            s = E @ c
            mu, sd = s[keep].mean(), s[keep].std() + 1e-6
            for i, v in zip(photos, s):
                ident[i["id"]] = {"method": "embed", "sim": round(float(v), 4), "outlier": bool(v < mu - 2.5 * sd and v < 0.75)}
        project.set_meta(identity={"sig": sig, "map": {str(k): v for k, v in ident.items()}})
        bus.publish("identity", project=project.id)
