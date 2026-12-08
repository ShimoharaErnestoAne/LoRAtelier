"""Post-Hoc EMA merging of saved LoRA checkpoints of a training run.

Runs musubi-tuner's bundled `lora_post_hoc_ema.py` (Apache-2.0) in `envs/train` without modifying
the engine checkout.  Merging several checkpoints from the latter half of a training run via
Power Function EMA (sigma_rel) or fixed decay (beta) smooths step-to-step weight variance and
often produces a more stable LoRA than any single saved step.
"""
from __future__ import annotations

import os
import subprocess
import time
import uuid
from pathlib import Path

from . import config
from .events import bus
from .training import ACTIVE, engine_cwd, engine_env, lora_file_complete, run_out_dir


def ema_script() -> Path:
    return engine_cwd("musubi-tuner") / "lora_post_hoc_ema.py"


def available() -> bool:
    return config.TRAIN_PYTHON.exists() and ema_script().is_file()


def _sort_key(c: dict) -> tuple:
    # Positive training steps first in ascending order, then final (step is None), then prior EMA merges if any
    s = c.get("step")
    if s is None:
        return (1, 0, c.get("id", 0))
    if s > 0:
        return (0, int(s), c.get("id", 0))
    return (2, -int(s), c.get("id", 0))


def build_command(paths: list[str], out_file: Path, sigma_rel: float | None = 0.05, beta: float = 0.95) -> list[str]:
    cmd = [str(config.TRAIN_PYTHON), str(ema_script()), *paths, "--no_sort", "--output_file", str(out_file)]
    if sigma_rel is not None:
        cmd += ["--sigma_rel", str(float(sigma_rel))]
    else:
        cmd += ["--beta", str(float(beta))]
    return cmd


def merge_run_checkpoints(project, run_id: int, ckpt_paths: list[str] | None = None,
                          sigma_rel: float | None = 0.05, beta: float = 0.95) -> dict:
    """Merge 2+ LoRA checkpoints of `run_id` into a new saved LoRA registered with negative step (-1, -2, ...)."""
    run = project.run(run_id)
    if not run:
        raise ValueError("その学習の回は見つかりません。")
    if run["status"] in ACTIVE:
        raise ValueError("学習が完了または停止したあとで EMA 合成できます。")
    if sigma_rel is not None and not (0.005 <= float(sigma_rel) <= 0.5):
        raise ValueError("sigma_rel は 0.005〜0.5 の範囲で指定してください（推奨: 0.05〜0.15）。")
    if sigma_rel is None and not (0.0 < float(beta) < 1.0):
        raise ValueError("beta は 0 より大きく 1 未満の値で指定してください。")

    all_loras = [c for c in project.checkpoints(run_id) if c["kind"] == "lora" and Path(c["path"]).is_file()]
    if ckpt_paths:
        wanted = set(ckpt_paths)
        chosen = [c for c in all_loras if c["path"] in wanted]
    else:
        # Default: regular checkpoints (excluding previous EMA outputs), newest up to 4
        regular = sorted([c for c in all_loras if c["step"] is None or c["step"] > 0], key=_sort_key)
        chosen = regular[-4:]
    chosen.sort(key=_sort_key)
    if len(chosen) < 2:
        raise ValueError("Post-Hoc EMA 合成には、同じ回の保存版 LoRA が 2 つ以上必要です。")
    if not available():
        raise RuntimeError("EMA 合成スクリプト（musubi-tuner / envs\\train）が見つかりません。setup.bat を確認してください。")

    snap = run["config"]
    out_dir = run_out_dir(Path(run["run_dir"]), snap)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Next negative step index (-1, -2, ...)
    existing_neg = [int(c["step"]) for c in project.checkpoints(run_id) if c["kind"] == "lora" and c["step"] is not None and int(c["step"]) < 0]
    ema_n = (max(-s for s in existing_neg) + 1) if existing_neg else 1
    out_name = f"{snap.get('output_name') or 'lora'}-ema{ema_n}.safetensors"
    dest = out_dir / out_name
    tmp = out_dir / f".{out_name}.{uuid.uuid4().hex[:8]}.part.safetensors"

    cmd = build_command([c["path"] for c in chosen], tmp, sigma_rel=sigma_rel, beta=beta)
    env = engine_env("musubi-tuner")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    try:
        r = subprocess.run(cmd, cwd=str(engine_cwd("musubi-tuner")), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=env, creationflags=flags, timeout=600)
        if r.returncode != 0:
            tail = ((r.stderr or r.stdout or "").strip().splitlines() or ["原因不明"])[-6:]
            raise RuntimeError("Post-Hoc EMA 合成に失敗しました: " + " / ".join(tail))
        if not tmp.is_file() or not lora_file_complete(tmp):
            raise RuntimeError("Post-Hoc EMA 合成の出力ファイルが不完全です。")
        os.replace(tmp, dest)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass

    step_val = -ema_n
    with project.tx() as db:
        db.execute("INSERT OR REPLACE INTO checkpoints(run_id, step, path, kind, created) VALUES(?,?,?,?,?)",
                   (run_id, step_val, str(dest), "lora", time.time()))
    bus.publish("checkpoints", project=project.id, run=run_id)
    return {
        "step": step_val,
        "label": f"EMA 合成 #{ema_n}",
        "path": str(dest),
        "sources": [c["step"] if c["step"] is not None else "final" for c in chosen],
        "sigma_rel": sigma_rel,
        "beta": beta,
    }
