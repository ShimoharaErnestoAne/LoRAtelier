"""「オプティマイザーの追加オプション」(optimizer_args): read like the engines read it, refused before the start when the
engine would refuse it, and given to every engine in its own form."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import toml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lorastudio import config, presets, training  # noqa: E402

V = {"max_train_steps": 100, "save_every_n_steps": 50, "seed": 1, "learning_rate": 4e-4, "network_dim": 16,
     "network_alpha": 16, "optimizer_type": "AdamW", "lr_scheduler": "constant", "resolution": 1024,
     "train_batch_size": 1}


def _engine_read(pairs: list[str]) -> dict:
    # what sd-scripts (library/optimizer.py) and musubi-tuner (training/trainer_base.py) do with each pair
    out = {}
    for arg in pairs:
        key, value = arg.split("=")
        out[key] = ast.literal_eval(value)
    return out


def test_written_pairs_are_read_by_the_engines_as_meant():
    v = {**V, "optimizer_args": "weight_decay=0.01 betas=0.9,0.99, decouple=True eps=1e-8; d_coef=2"}
    assert _engine_read(presets.engine_optimizer_args(v)) == {
        "weight_decay": 0.01, "betas": (0.9, 0.99), "decouple": True, "eps": 1e-8, "d_coef": 2}
    v2 = {**V, "optimizer_args": "betas=(0.9, 0.999) mode='fast'"}
    assert _engine_read(presets.engine_optimizer_args(v2)) == {"betas": (0.9, 0.999), "mode": "fast"}
    assert presets.engine_optimizer_args({**V, "optimizer_args": "  "}) == []
    assert presets.validate("sdxl", {**V, "optimizer_args": "weight_decay=0.01 betas=0.9,0.99"}) == []


@pytest.mark.parametrize("text, word", [
    ("0.01", "名前=値"),                       # no name
    ("weight_decay=", "値がありません"),
    ("mode=fast", "読めません"),               # a word without quotes: literal_eval refuses it in the engine too
    ("weight_decay=0.01 weight_decay=0.02", "2 回"),
    ("lr=1e-4", "学習率"),
])
def test_values_the_engine_would_refuse_stop_before_the_start(text, word):
    errs = presets.validate("sdxl", {**V, "optimizer_args": text})
    assert errs and any(word in e for e in errs)


def test_engines_get_the_pairs(tmp_path):
    run_dir = tmp_path / "実行 1"
    (run_dir / "output").mkdir(parents=True)
    v = {**V, "optimizer_args": "weight_decay=0.05 betas=0.9,0.99"}
    sd = {"model": {"family": "sdxl", "variant": "illustrious", "files": {"ckpt": "m.safetensors"}}, "engine": "sd-scripts",
          "values": v, "output_name": "x"}
    cfg = toml.load(training.build_commands(sd, run_dir, None)[-1][1][-1])
    assert cfg["optimizer_args"] == ["weight_decay=0.05", "betas=0.9,0.99"]
    mu = {"model": {"family": "zimage", "variant": "zimage_base",
                    "files": {"ckpt": "d.safetensors", "vae": "v.safetensors", "te": "t.safetensors"}},
          "engine": "musubi-tuner", "values": {**v, "optimizer_type": "AdamW8bit"}, "output_name": "x"}
    cfg = toml.load(training.build_commands(mu, run_dir, None)[-1][1][-1])
    assert cfg["optimizer_args"] == ["weight_decay=0.05", "betas=0.9,0.99"]
    none = toml.load(training.build_commands({**sd, "values": {**V, "optimizer_args": ""}}, run_dir, None)[-1][1][-1])
    assert "optimizer_args" not in none                   # nothing written: the optimizer's own defaults


def test_ai_toolkit_gets_a_dict_and_no_second_eps(tmp_path):
    v = {**presets.defaults("h3_image", "character", "h3_image", 20, 24000), "optimizer_args": "weight_decay=0.01 betas=0.9,0.99"}
    snap = {"kind": "character", "trigger": "t", "engine": "ai-toolkit", "output_name": "x", "values": v, "items": [],
            "model": {"family": "h3_image", "variant": "h3_image",
                      "files": {"ckpt": "d.safetensors", "te": "t.safetensors", "vae": "v.safetensors"}}}
    train = training.aitk_config(snap, tmp_path)["config"]["process"][0]["train"]
    assert train["optimizer_params"] == {"weight_decay": 0.01, "betas": [0.9, 0.99]}
    assert json.loads(json.dumps(train))["optimizer_params"]["betas"] == [0.9, 0.99]   # written as JSON
    # ai-toolkit passes eps=1e-6 itself for adamw8bit: a second one would stop the run
    assert any("eps" in e for e in presets.validate("h3_image", {**v, "optimizer_args": "eps=1e-8"}))
    assert not presets.validate("h3_image", {**v, "optimizer_type": "automagic", "optimizer_args": "eps=1e-8"})


def test_the_field_is_offered_for_every_kind():
    for fam, kind, variant in (("sdxl", "character", "illustrious"), ("zimage", "style", "zimage_base"),
                               ("h3_image", "character", "h3_image"), ("sdxl", "enhance", "illustrious")):
        d = presets.defaults(fam, kind, variant, 20, 16000, method="words" if kind == "enhance" else None)
        assert d["optimizer_args"] == ""
        values, changed = presets.merged(d, {"optimizer_args": "weight_decay=0.01"})
        assert values["optimizer_args"] == "weight_decay=0.01" and changed == ["optimizer_args"]
    assert "optimizer_args" in presets.FAMILY_KEYS        # not copied to a project of another model family


def test_sd_scripts_builds_the_optimizer_with_them(tmp_path):
    """The engine itself: sd-scripts' own argument parser and get_optimizer, on the TOML this tool writes."""
    py = config.TRAIN_PYTHON
    sd = config.SD_SCRIPTS_DIR
    if not (Path(py).exists() and (Path(sd) / "library" / "optimizer.py").is_file()):
        pytest.skip("envs/train or sd-scripts not installed")
    run_dir = tmp_path / "run"
    (run_dir / "output").mkdir(parents=True)
    snap = {"model": {"family": "sdxl", "variant": "illustrious", "files": {"ckpt": "m.safetensors"}}, "engine": "sd-scripts",
            "values": {**V, "optimizer_args": "weight_decay=0.05 betas=0.9,0.99"}, "output_name": "x"}
    cfg_path = training.build_commands(snap, run_dir, None)[-1][1][-1]
    probe = tmp_path / "probe" / "probe.py"
    probe.parent.mkdir()
    probe.write_text('''import argparse, json, os, sys
sd, cfg_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, sd)
os.chdir(sd)
import toml, torch
from library import args as args_util, optimizer as optimizer_util
parser = argparse.ArgumentParser()
args_util.add_optimizer_arguments(parser)
known = {a.dest for a in parser._actions}
cfg = toml.load(cfg_path)
args = parser.parse_args([], namespace=argparse.Namespace(**{k: v for k, v in cfg.items() if k in known}))
for k, d in (("fused_backward_pass", False), ("gradient_accumulation_steps", 1), ("deepspeed", False)):
    if not hasattr(args, k):
        setattr(args, k, d)
_, _, opt = optimizer_util.get_optimizer(args, [torch.nn.Parameter(torch.zeros(2))])
g = opt.param_groups[0]
print("RESULT " + json.dumps({"class": type(opt).__name__, "weight_decay": g["weight_decay"], "betas": list(g["betas"])}))
''', encoding="utf-8")
    r = subprocess.run([str(py), "-I", str(probe), str(sd), str(cfg_path)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, r.stderr[-2000:]
    got = json.loads(line[-1][7:])
    assert got == {"class": "AdamW", "weight_decay": 0.05, "betas": [0.9, 0.99]}
