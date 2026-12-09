"""Training presets per (family, kind), expressed in each engine's own option names.

* Values come from the engine documentation (sd-scripts docs/train_SDXL-en.md,
  docs/anima_train_network.md, musubi-tuner docs/krea2.md, docs/zimage.md) and are adjusted by the
  verification log (docs/VERIFICATION.md).  Engine option names are never mixed.
* The user-facing "basic" fields are a small common set; everything else is per-engine
  "advanced" and shown in the detail screen with "changed from default" markers.
* PRESET_VERSION is recorded in every run so results can be traced after preset changes.
"""
from __future__ import annotations

import ast
import math
import re

PRESET_VERSION = "2026.10.07-2"
# -2: SDXL lr 1e-4 / alpha=dim/2 -> lr 4e-4 / alpha=dim.  Verified on Illustrious-XL v2.0 (Pepper, 20 images):
#     the old values trained to completion but the character did not appear (CCIP diff 0.28 vs base 0.40);
#     the new values reproduced the character in new poses/backgrounds (CCIP diff 0.12 at step 1200).

# Common fields shown in the detail screen: key -> (label, type, help)
FIELDS = {
    "max_train_steps": ("学習ステップ数", "int", "多すぎると素材の構図に固執し、少なすぎると特徴が弱くなります。途中保存を比較して選べます。"),
    "save_every_n_steps": ("保存間隔（ステップ）", "int", "この間隔で途中の LoRA を保存し、結果画面で比較できます。"),
    "learning_rate": ("学習率", "float", ""),
    "network_dim": ("rank (network_dim)", "int", "大きいほど表現力が増えファイルも大きくなります。"),
    "network_alpha": ("alpha", "float", ""),
    "resolution": ("学習解像度", "int", "縦横比は保持し、エンジンの解像度別振り分け (bucket) を使います。"),
    "train_batch_size": ("バッチサイズ", "int", ""),
    "seed": ("seed", "int", ""),
    "optimizer_type": ("オプティマイザー", "str", ""),
    "optimizer_args": ("オプティマイザーの追加オプション", "str",
                       "「名前=値」を空白で区切って書きます（例: weight_decay=0.01 betas=0.9,0.99）。空のときは、"
                       "オプティマイザーごとの既定値で学習します。受け付ける名前はオプティマイザーごとに違うので、"
                       "オプティマイザーを変えたときは書いた名前を確かめてください。学習率は「学習率」の欄で決めます。"),
    "lr_scheduler": ("学習率スケジューラー", "str", ""),
    "blocks_to_swap": ("ブロックスワップ数", "int", "VRAM が足りないときに増やします（遅くなります）。"),
    "gradient_checkpointing_skip_blocks": ("勾配チェックポイント除外ブロック数", "int",
                                           "VRAM に余裕があるとき増やすと学習が速くなります（0 = 全ブロック省メモリ、Anima / MOSS-Image 用）。"),
    "caption_dropout_rate": ("説明文ドロップアウト率", "float", ""),
    # MOSS-Image only: chosen from the GPU's VRAM (sd-scripts docs/moss_image_train_network.md 7.1)
    "convrot_int8": ("本体を INT8 で読み込む（1 = はい、0 = いいえ）", "int",
                     "1 にすると、学習中の本体の VRAM が約半分になります。INT8 版のファイルを使っているときは、この値に関係なく INT8 で読み込みます。"),
    "convrot_int8_text_encoder": ("テキストエンコーダーを INT8 で読み込む（1 = はい、0 = いいえ）", "int",
                                  "1 にすると、説明文の前処理に使う VRAM が約半分（約 16GB → 8GB）になります。"),
    # enhance (texture) LoRA only
    "copy_steps": ("下準備の学習ステップ数", "int", "画像の組から作るとき、加工前の側を覚え込ませる下準備の長さです。短すぎると、質感以外の違いまで LoRA に入ります。"),
    "leco_guidance": ("効果の強さ（学習時）", "float", "言葉から作るとき、大きいほど効果の強い LoRA になります（目安 1〜3）。"),
}

_BASE_STEPS = {("sdxl", "character"): 1600, ("sdxl", "style"): 2400,
               ("anima", "character"): 1600, ("anima", "style"): 2400,
               ("krea2", "character"): 1200, ("krea2", "style"): 1600,
               ("qwen_image", "character"): 1200, ("qwen_image", "style"): 1600,
               ("qwen_image21", "character"): 1200, ("qwen_image21", "style"): 1600,
               ("zimage", "character"): 1200, ("zimage", "style"): 1600,
               ("moss_image", "character"): 1200, ("moss_image", "style"): 1600,
               ("h3_image", "character"): 1200, ("h3_image", "style"): 1600}


def auto_steps(family: str, kind: str, n_images: int) -> int:
    """Steps grow slowly with dataset size; the run saves several checkpoints so both
    under- and over-training can be checked on the results screen (never "fixed by count")."""
    # concept (body type etc.): same as a character for now - one feature shared by all images (unverified)
    base = _BASE_STEPS[(family, "character" if kind == "concept" else kind)]
    factor = min(1.6, max(0.8, (max(n_images, 1) / 20) ** 0.3))
    return int(round(base * factor / 100) * 100)


def defaults(family: str, kind: str, variant: str, n_images: int, vram_mb: int | None, method: str | None = None) -> dict:
    if kind == "enhance":
        return {**_enhance_defaults(family, method, n_images, vram_mb), "optimizer_args": ""}
    steps = auto_steps(family, kind, n_images)
    save_every = max(100, int(round(steps / 8 / 50) * 50))
    d = {"max_train_steps": steps, "save_every_n_steps": save_every, "seed": 42, "resolution": 1024,
         "caption_dropout_rate": 0.0}
    if family == "sdxl":
        d.update(learning_rate=4e-4, network_dim=32 if kind == "style" else 16,
                 network_alpha=32 if kind == "style" else 16, train_batch_size=2,
                 optimizer_type="AdamW8bit", lr_scheduler="cosine_with_restarts")
        if vram_mb and vram_mb < 11000:
            d["train_batch_size"] = 1
    elif family == "anima":
        d.update(learning_rate=1e-4, network_dim=32 if kind == "style" else 16,
                 network_alpha=32 if kind == "style" else 16, train_batch_size=2,
                 optimizer_type="AdamW8bit", lr_scheduler="constant", blocks_to_swap=0,
                 gradient_checkpointing_skip_blocks=0)
        if variant == "anima29":
            # 40 blocks instead of 28 (about 1.4x the weights and activations): estimated, not measured
            if vram_mb and vram_mb < 14000:
                d.update(train_batch_size=1, blocks_to_swap=16)
            elif vram_mb and vram_mb < 20000:
                d.update(train_batch_size=1)
        elif vram_mb and vram_mb < 14000:
            d.update(train_batch_size=1, blocks_to_swap=10)
    elif family == "krea2":
        # 12.9B DiT: fp8 (scaled) base + block swap is required on a 16GB card
        swap = 0
        if vram_mb:
            swap = 26 if vram_mb < 13000 else (16 if vram_mb < 20000 else (6 if vram_mb < 30000 else 0))
        d.update(learning_rate=1e-4, network_dim=32, network_alpha=32, train_batch_size=1,
                 optimizer_type="adamw8bit", lr_scheduler="constant", blocks_to_swap=swap)
    elif family == "qwen_image":
        # 20B DiT (60 blocks), fp8 scaled.  musubi-tuner docs/qwen_image.md: 24GB with swap 16, 12GB with swap 45;
        # lr 5e-5, dim 16.  Swap for 16GB interpolated, unverified.
        swap = 0
        if vram_mb:
            swap = 45 if vram_mb < 14000 else (36 if vram_mb < 20000 else (16 if vram_mb < 30000 else 0))
        d.update(learning_rate=5e-5, network_dim=16, network_alpha=16, train_batch_size=1,
                 optimizer_type="adamw8bit", lr_scheduler="constant", blocks_to_swap=swap)
    elif family == "qwen_image21":
        # Experimental (PR #1145 docs): lr 1e-4, dim/alpha 16, swap < 32.  Swap values are guesses, unverified.
        swap = 0
        if vram_mb:
            swap = 24 if vram_mb < 14000 else (16 if vram_mb < 20000 else (8 if vram_mb < 30000 else 0))
        d.update(learning_rate=1e-4, network_dim=16, network_alpha=16, train_batch_size=1,
                 optimizer_type="adamw8bit", lr_scheduler="constant", blocks_to_swap=swap)
    elif family == "zimage":
        # 6B DiT (30 layers + refiners), fp8 scaled.  musubi-tuner docs/zimage.md example: lr 1e-4, dim 32,
        # flow shift 2.0.  Block swap below 14GB is a guess, unverified.
        d.update(learning_rate=1e-4, network_dim=32, network_alpha=32, train_batch_size=1,
                 optimizer_type="adamw8bit", lr_scheduler="constant", blocks_to_swap=0)
        if vram_mb and vram_mb < 14000:
            d["blocks_to_swap"] = 14
    elif family == "moss_image":
        # 5B DiT (42 blocks), sd-scripts docs/moss_image_train_network.md: lr 1e-4 for alpha 1, dim 16, AdamW8bit.
        # VRAM guide (measured there on an RTX PRO 6000): 24GB bf16 DiT, 16GB ConvRot INT8 for DiT and text encoder
        # (9.1GB), 12GB INT8 + block swap 20-36, 8GB not supported.  MOSS-LoRA-Trainer v0.1.2 (推奨モデル.txt)
        # measured ~10.8 / 12GB with INT8 files and swap 16 on an RTX 4070, so 12GB cards get 16; cards below
        # 11.5GB keep the docs' safer 28 (a guess).  None of these has run in this tool.
        int8_dit, int8_te, swap = 1, 1, 0
        if vram_mb:
            int8_dit = 0 if vram_mb >= 19000 else 1
            int8_te = 0 if vram_mb >= 23000 else 1
            swap = 28 if vram_mb < 11500 else 16 if vram_mb < 13500 else 0
        d.update(learning_rate=1e-4, network_dim=16, network_alpha=1.0, train_batch_size=1, optimizer_type="AdamW8bit",
                 lr_scheduler="constant", blocks_to_swap=swap, gradient_checkpointing_skip_blocks=0,
                 convrot_int8=int8_dit, convrot_int8_text_encoder=int8_te)
    elif family == "h3_image":
        # ai-toolkit (arch minimax_h3_image), in its own option names.  The arch's UI defaults (ui.tsx): LoRA rank and
        # alpha 16; its general defaults: lr 1e-4, adamw8bit, constant schedule, batch 1.  The model is made for 4 MP
        # and more ("lower resolutions show more artifacts"), so it trains at 2048 (the 4 MP its own samples use).
        # The step counts are this tool's, as for the other DiT families.  None of this has run in this tool.
        d.update(learning_rate=1e-4, network_dim=16, network_alpha=16, train_batch_size=1, optimizer_type="adamw8bit",
                 lr_scheduler="constant", resolution=2048)
    if family in NO_CAPTION_DROPOUT:
        del d["caption_dropout_rate"]   # not shown, not varied in まとめて予約
    d["optimizer_args"] = ""   # none: each optimizer's own defaults
    return d


# musubi-tuner families: the dataset config written for them (training._ds_musubi) has no caption dropout
NO_CAPTION_DROPOUT = ("krea2", "qwen_image", "qwen_image21", "zimage")


def _enhance_defaults(family: str, method: str | None, n_images: int, vram_mb: int | None) -> dict:
    """Texture / enhancement LoRA (enhance.py), SDXL only.  Starting points, unverified:
    * words (LECO): sd-scripts docs/train_leco.md "Recommended Starting Settings" for SDXL
      (dim 8-16, lr 1e-4, 500-2000 steps, guidance 1-3).
    * pair: the "copy" LoRA must reproduce the processed images closely, so it gets the same length as a
      character run (which reproduced characters at lr 4e-4 / 1200-1600 steps on Illustrious, VERIFICATION.md);
      the difference LoRA is trained the same way on top of the merged model."""
    if method == "words":
        # Each LECO step first generates part of an image (up to max_denoising_steps with CFG) and then learns, so a
        # step is far heavier than in image training: measured ~18 s/step at 1024px / 40 denoising steps on a
        # 16GB GPU.  768px and 20 denoising steps (training.py): ~9.4 s/step measured, 500 steps ~80 min.
        return {"max_train_steps": 500, "save_every_n_steps": 100, "seed": 42, "resolution": 768, "learning_rate": 1e-4,
                "network_dim": 8, "network_alpha": 4, "optimizer_type": "AdamW8bit", "lr_scheduler": "constant",
                "leco_guidance": 1.5}
    steps = auto_steps(family, "character", n_images)
    d = {"max_train_steps": steps, "save_every_n_steps": max(100, int(round(steps / 6 / 50) * 50)), "seed": 42,
         "resolution": 1024, "caption_dropout_rate": 0.0, "learning_rate": 4e-4, "network_dim": 16, "network_alpha": 16,
         "train_batch_size": 2, "optimizer_type": "AdamW8bit", "lr_scheduler": "constant", "copy_steps": steps}
    if vram_mb and vram_mb < 11000:
        d["train_batch_size"] = 1
    return d


def merged(defaults_: dict, overrides: dict) -> tuple[dict, list[str]]:
    """Apply user overrides; returns (values, list of changed keys).  Unknown keys are ignored.
    "steps_scale" / "save_count" (set when settings were copied from elsewhere) keep the step count
    relative to the automatic value, so it still follows the number of images."""
    ov = overrides or {}
    out = dict(defaults_)
    changed = []
    for k, v in ov.items():
        if k in out and v is not None and v != "" and v != out[k]:
            out[k] = v
            changed.append(k)
    if ov.get("steps_scale") and "max_train_steps" not in ov:
        s = max(100, int(round(defaults_["max_train_steps"] * float(ov["steps_scale"]) / 50) * 50))
        if s != out["max_train_steps"]:
            out["max_train_steps"] = s
            changed.append("max_train_steps")
    if ov.get("save_count") and "save_every_n_steps" not in ov:
        e = max(10, min(out["max_train_steps"], int(round(out["max_train_steps"] / float(ov["save_count"]) / 10) * 10)))
        if e != out["save_every_n_steps"]:
            out["save_every_n_steps"] = e
            changed.append("save_every_n_steps")
    return out, changed


# Settings whose sensible values depend on the model family (engine docs give different values per family).
# They are copied only between projects of the same family.
FAMILY_KEYS = {"learning_rate", "network_dim", "network_alpha", "train_batch_size", "optimizer_type", "optimizer_args",
               "lr_scheduler", "blocks_to_swap", "gradient_checkpointing_skip_blocks",
               "convrot_int8", "convrot_int8_text_encoder"}
_STEP_KEYS = {"max_train_steps", "save_every_n_steps"}


def snapshot(family: str, defaults_: dict, overrides: dict) -> dict:
    """The user's changes in a form that can be applied to another project (or kept as a preset).
    Step count and save interval are stored both relative (scale / number of saves) and as fixed values."""
    values, changed = merged(defaults_, overrides)
    snap = {"family": family, "values": {k: values[k] for k in changed if k not in _STEP_KEYS}}
    if "max_train_steps" in changed:
        snap["steps_scale"] = round(values["max_train_steps"] / defaults_["max_train_steps"], 3)
    if "save_every_n_steps" in changed:
        snap["save_count"] = round(values["max_train_steps"] / values["save_every_n_steps"], 3)
    if _STEP_KEYS & set(changed):
        snap["fixed_steps"] = {k: values[k] for k in _STEP_KEYS}   # both, as they were in the source
    return snap


def apply_snapshot(snap: dict, family: str, fixed_steps: bool = False) -> tuple[dict, list[str]]:
    """Overrides for a project of `family` built from a snapshot; returns (overrides, skipped keys).
    Family-dependent keys are skipped when the families differ (the target family's defaults stay)."""
    same = snap.get("family") == family
    ov, skipped = {}, []
    for k, v in (snap.get("values") or {}).items():
        if k not in FIELDS:
            continue
        if k in FAMILY_KEYS and not same:
            skipped.append(k)
        else:
            ov[k] = v
    if fixed_steps and snap.get("fixed_steps"):
        ov.update({k: v for k, v in snap["fixed_steps"].items() if k in _STEP_KEYS})
    else:
        for k in ("steps_scale", "save_count"):
            if snap.get(k):
                ov[k] = snap[k]
    return ov, skipped


# families whose engine can keep part of the model in system memory while training (blocks_to_swap): the largest value
BLOCK_SWAP_MAX = {"anima": 26, "krea2": 26, "qwen_image": 58, "qwen_image21": 31, "zimage": 28, "moss_image": 40}
# sd-scripts v0.13.0 partial gradient checkpointing (--gradient_checkpointing_skip_blocks): Anima / MOSS-Image
# The engine refuses more than the model's block count after loading it: Anima 2B has 28 blocks (the engine's
# fixed count), Anima 2.9B (variant anima29, built by bridges/anima_blocks.py) 40, MOSS-Image 42.
SKIP_BLOCKS_MAX = {"anima": 28, "moss_image": 42}
SKIP_BLOCKS_MAX_VARIANT = {"anima29": 40}


def skip_blocks_max(family: str, variant: str | None = None) -> int | None:
    return SKIP_BLOCKS_MAX_VARIANT.get(variant or "", SKIP_BLOCKS_MAX.get(family))


def is_prodigy(opt: str) -> bool:
    low = str(opt or "").strip().lower()
    return low == "prodigy" or low.startswith("prodigy") or ".prodigy" in low


def is_schedulefree(opt: str) -> bool:
    return "schedulefree" in str(opt or "").strip().lower()


def optimizer_presets(family: str) -> list[dict]:
    """Curated optimizer choices installed in the family's training environment, with compatible LR/scheduler hints."""
    if family in AITK_FAMILIES:
        return [
            {"value": "adamw8bit", "label": "adamw8bit（標準・省 VRAM）"},
            {"value": "automagic", "label": "automagic（学習率を自動調整）", "lr_scheduler": "constant"},
            {"value": "prodigy", "label": "prodigy（学習率を自動調整・LR=1.0）", "learning_rate": 1.0, "lr_scheduler": "constant"},
        ]
    if family in NO_CAPTION_DROPOUT:
        return [
            {"value": "adamw8bit", "label": "adamw8bit（標準・省 VRAM）"},
            {"value": "adamw", "label": "adamw（フル精度）"},
            {"value": "adafactor", "label": "adafactor（省メモリ・適応型）"},
        ]
    return [
        {"value": "AdamW8bit", "label": "AdamW8bit（標準・省 VRAM）"},
        {"value": "AdamWScheduleFree", "label": "AdamWScheduleFree（スケジュール調整不要・constant 推奨）",
         "lr_scheduler": "constant"},
        {"value": "Prodigy", "label": "Prodigy（学習率を自動調整・LR=1.0）",
         "learning_rate": 1.0, "lr_scheduler": "constant"},
        {"value": "prodigyplus.ProdigyPlusScheduleFree",
         "label": "ProdigyPlusScheduleFree（学習率・スケジュール自動調整・LR=1.0）",
         "learning_rate": 1.0, "lr_scheduler": "constant"},
    ]


_ARG_NAME = re.compile(r"(?:^|(?<=[\s,;]))([A-Za-z_]\w*)\s*=")
# ai-toolkit passes these itself next to optimizer_params (toolkit/optimizer.py get_optimizer at the pinned commit):
# lr always, eps=1e-6 for every optimizer but these (a second eps would stop the run: "multiple values")
_AITK_OWN_EPS_OK = ("automagic", "lion", "adafactor", "adamconvrot")


def parse_optimizer_args(text) -> list[tuple[str, str, object]]:
    """「オプティマイザーの追加オプション」: "name=value" pairs separated by spaces (or commas / semicolons between
    pairs).  Returns (name, value as written, value read).  The engines read each value with ast.literal_eval
    (sd-scripts library/optimizer.py, musubi-tuner training/trainer_base.py), so it is read the same way here and a
    value they would refuse is refused before the start.  Raises ValueError with a message for the page."""
    s = str(text or "").strip()
    if not s:
        return []
    found = list(_ARG_NAME.finditer(s))
    if not found or s[:found[0].start()].strip(" ,;"):
        raise ValueError("オプティマイザーの追加オプションは「名前=値」の形で書いてください（例: weight_decay=0.01）。")
    out, seen = [], set()
    for i, m in enumerate(found):
        name = m.group(1)
        end = found[i + 1].start() if i + 1 < len(found) else len(s)
        raw = s[m.end():end].strip().rstrip(",;").strip()
        if not raw:
            raise ValueError(f"オプティマイザーの追加オプション「{name}」の値がありません。")
        if name in seen:
            raise ValueError(f"オプティマイザーの追加オプション「{name}」が 2 回書かれています。")
        seen.add(name)
        if "=" in raw:
            raise ValueError(f"オプティマイザーの追加オプション「{name}」の値に「=」は使えません。")
        try:
            val = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            raise ValueError(f"オプティマイザーの追加オプション「{name}」の値「{raw}」を読めません。数（0.01、1e-8）、"
                             "True / False、0.9,0.99 のような数の組で書き、文字は '...' で囲んでください。") from None
        out.append((name, raw, val))
    return out


def engine_optimizer_args(values: dict) -> list[str]:
    """The pairs for sd-scripts / musubi-tuner (optimizer_args = ["name=value", ...])."""
    return [f"{n}={raw}" for n, raw, _ in parse_optimizer_args(values.get("optimizer_args"))]


def aitk_optimizer_params(values: dict) -> dict:
    """The pairs for ai-toolkit (train.optimizer_params, a dict given to the optimizer as keyword arguments)."""
    def plain(v):
        return [plain(x) for x in v] if isinstance(v, (tuple, list)) else v
    return {n: plain(v) for n, _, v in parse_optimizer_args(values.get("optimizer_args"))}


def _optimizer_args_errors(family: str, values: dict) -> list[str]:
    try:
        pairs = parse_optimizer_args(values.get("optimizer_args"))
    except ValueError as e:
        return [str(e)]
    names = {n for n, _, _ in pairs}
    errs = []
    if names & {"lr", "learning_rate"}:
        errs.append("学習率は、オプティマイザーの追加オプションではなく「学習率」の欄で決めてください。")
    if family in AITK_FAMILIES and "eps" in names:
        opt = str(values.get("optimizer_type") or "").lower()
        if not opt.startswith(_AITK_OWN_EPS_OK):
            errs.append(f"このモデルの学習エンジン（ai-toolkit）は、オプティマイザー「{values.get('optimizer_type')}」の eps を"
                        "自分で決めて渡すため、追加オプションに eps は書けません。")
    return errs


def validate(family: str, values: dict, variant: str | None = None) -> list[str]:
    """Reject inconsistent settings instead of sending them to the engine."""
    errs = []
    if values["max_train_steps"] < 50:
        errs.append("学習ステップ数は 50 以上にしてください。")
    if values["save_every_n_steps"] <= 0 or values["save_every_n_steps"] > values["max_train_steps"]:
        errs.append("保存間隔は 1 以上、学習ステップ数以下にしてください。")
    lr_max = 2.0 if is_prodigy(values.get("optimizer_type")) else 1e-2
    if not (1e-7 <= float(values["learning_rate"]) <= lr_max):
        errs.append(f"学習率が範囲外です (1e-7 〜 {lr_max:g})。")
    if int(values["network_dim"]) < 1 or int(values["network_dim"]) > 256:
        errs.append("rank は 1〜256 にしてください。")
    if "resolution" in values and (values["resolution"] % 64 or not (512 <= values["resolution"] <= 2048)):
        errs.append("学習解像度は 512〜2048 の 64 の倍数にしてください。")
    if values.get("train_batch_size", 1) < 1:
        errs.append("バッチサイズは 1 以上にしてください。")
    bmax = BLOCK_SWAP_MAX.get(family)
    if bmax is not None and not (0 <= int(values.get("blocks_to_swap", 0)) <= bmax):
        errs.append(f"ブロックスワップ数は 0〜{bmax} にしてください。")
    smax = skip_blocks_max(family, variant)
    if smax is not None and not (0 <= int(values.get("gradient_checkpointing_skip_blocks", 0)) <= smax):
        errs.append(f"勾配チェックポイント除外ブロック数は 0〜{smax} にしてください。")
    if family == "krea2" and int(values.get("train_batch_size", 1)) > 1 and int(values.get("blocks_to_swap", 0)) > 0:
        pass  # allowed, just slow
    for k in ("convrot_int8", "convrot_int8_text_encoder"):
        if k in values and int(values[k]) not in (0, 1):
            errs.append(f"「{FIELDS[k][0]}」は 0 か 1 にしてください。")
    if "copy_steps" in values and int(values["copy_steps"]) < 50:
        errs.append("下準備の学習ステップ数は 50 以上にしてください。")
    if "leco_guidance" in values and not (0.1 <= float(values["leco_guidance"]) <= 10):
        errs.append("効果の強さ（学習時）は 0.1〜10 にしてください。")
    if "caption_dropout_rate" in values:
        # a rate, not a percentage: 10 (meant as 10%) would drop the caption at every step, and the LoRA would be
        # trained to the end without its trigger word
        try:
            rate = float(values["caption_dropout_rate"])
        except (TypeError, ValueError):
            rate = -1.0
        if not (0 <= rate < 1):
            errs.append("説明文ドロップアウト率は 0 以上 1 未満の数で入れてください（10% なら 0.1）。")
    errs += _optimizer_args_errors(family, values)
    return errs


# Optimizer names the engines take as written, compared in lower case (sd-scripts library/optimizer.py get_optimizer,
# musubi-tuner training/trainer_base.py get_optimizer).  Any other name is looked up as a class of torch.optim (case
# sensitive), or imported as module.Class when it has a dot.
_SD_OPTIMIZERS = {"adamw", "adamw8bit", "pagedadamw8bit", "pagedadamw", "pagedadamw32bit", "lion", "lion8bit", "pagedlion8bit",
                  "sgdnesterov", "sgdnesterov8bit", "dadaptation", "dadaptadampreprint", "dadaptadagrad", "dadaptadam",
                  "dadaptadan", "dadaptadanip", "dadaptlion", "dadaptsgd", "prodigy", "adafactor", "radamschedulefree",
                  "adamwschedulefree", "sgdschedulefree"}
_MUSUBI_OPTIMIZERS = {"adamw", "adamw8bit", "adafactor"}
_TORCH_OPTIMIZERS = {"Adafactor", "Adadelta", "Adagrad", "Adam", "Adamax", "AdamW", "ASGD", "LBFGS", "NAdam", "RAdam", "RMSprop",
                     "Rprop", "SGD", "SparseAdam"}   # torch.optim.__all__ of the train env (torch 2.8)
# transformers SchedulerType (case sensitive) plus diffusers' piecewise_constant; "adafactor..." by its prefix;
# musubi-tuner also has "rex"
_SCHEDULERS = {"linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup", "inverse_sqrt",
               "reduce_lr_on_plateau", "cosine_with_min_lr", "cosine_warmup_with_min_lr", "warmup_stable_decay", "greedy",
               "piecewise_constant"}


# ai-toolkit (toolkit/optimizer.py get_optimizer, compared in lower case; dadaptation* / prodigy* by their prefix) and
# its schedulers (toolkit/scheduler.py get_lr_scheduler)
AITK_FAMILIES = ("h3_image",)
_AITK_OPTIMIZERS = {"adam8", "adamw8", "adam8bit", "ademamix8bit", "adamw8bit", "lion8bit", "adam", "adamw", "lion", "adagrad",
                    "adafactor", "automagic", "automagic2", "automagic3", "automagic4", "automagicexperiment", "adamconvrot"}
_AITK_SCHEDULERS = {"cosine", "cosine_with_restarts", "step", "constant", "linear", "constant_with_warmup"}


def setting_warnings(family: str, values: dict) -> list[str]:
    """Settings the engine would take but that are probably not what was meant (shown before the start; the start is
    not refused).  A misspelt optimizer or scheduler name fails only after the model has been loaded."""
    out = []
    musubi = family in NO_CAPTION_DROPOUT   # the musubi-tuner families
    opt = str(values.get("optimizer_type") or "")
    if family in AITK_FAMILIES:
        known_opt = opt.lower() in _AITK_OPTIMIZERS or opt.lower().startswith(("dadaptation", "prodigy"))
    else:
        known_opt = "." in opt or opt in _TORCH_OPTIMIZERS or opt.lower() in (_MUSUBI_OPTIMIZERS if musubi else _SD_OPTIMIZERS)
    if opt and not known_opt:
        out.append(f"オプティマイザー「{opt}」は、この学習エンジンが知っている名前の中にありません。綴りが違うと、モデルを読み込んだ"
                   "あとで学習が失敗します。入れた名前を確かめてください（初期値に戻すこともできます）。")
    sch = str(values.get("lr_scheduler") or "")
    if family in AITK_FAMILIES:
        known_sch = sch in _AITK_SCHEDULERS
    else:
        known_sch = sch in _SCHEDULERS or sch.startswith("adafactor") or (musubi and sch.lower() == "rex")
    if sch and not known_sch:
        out.append(f"学習率スケジューラー「{sch}」は、この学習エンジンが知っている名前の中にありません。綴りが違うと、モデルを読み込んだ"
                   "あとで学習が失敗します。入れた名前を確かめてください（名前は小文字で書きます。例: cosine、constant）。")
    if known_opt and is_schedulefree(opt) and sch and sch not in ("constant", "constant_with_warmup"):
        out.append(f"Schedule-Free 系オプティマイザー（{opt}）では学習率スケジューラーに「constant」を使うのが推奨です"
                   f"（現在: {sch}）。減衰スケジューラーを併用すると学習が途中で進みにくくなる場合があります。")
    try:
        lr_val = float(values.get("learning_rate") or 0)
    except (TypeError, ValueError):
        lr_val = 0.0
    if known_opt and is_prodigy(opt) and 0 < lr_val < 0.1:
        out.append(f"Prodigy 系オプティマイザー（{opt}）は学習率を自動調整するため、通常は学習率 1.0 を指定します"
                   f"（現在: {lr_val:g}）。小さい値のままだと特徴がほとんど学習されないことがあります。")
    if int(values.get("gradient_checkpointing_skip_blocks") or 0) > 0 and int(values.get("blocks_to_swap") or 0) > 0:
        out.append("勾配チェックポイント除外ブロック数とブロックスワップ数を同時に増やすと、VRAM 消費と転送が増えて不安定になる場合があります。")
    try:
        rate = float(values.get("caption_dropout_rate") or 0)
    except (TypeError, ValueError):
        rate = 0.0
    if 0.5 <= rate < 1:
        out.append(f"説明文ドロップアウト率が {rate:g} です。学習の半分以上で説明文（呼び出し語を含む）を使わないため、"
                   "呼び出し語が効きにくい LoRA になる可能性があります。")
    return out


def min_bucket_reso(resolution: int) -> int:
    """sd-scripts dataset setting: the shortest side a bucket may have.  The engine makes the buckets from the
    resolution's area with sides from this value up (library/model_util.py make_bucket_resolutions), so with the
    earlier fixed 512 a run at 512 had one square bucket and a run at 640 none beyond 1.5:1 - images of another
    shape were cropped to fit, without a word.  Half the resolution keeps the range a 1024 run has (up to 4:1);
    1024 and above stay at 512, so their buckets (and caches) are as before."""
    return max(256, min(512, int(resolution) // 2 // 64 * 64))


def estimate_disk_gb(family: str, values: dict) -> float:
    """Rough upper bound of disk use for a run (checkpoints + resume states + caches).  musubi-tuner runs and
    texture LoRA runs from image pairs save no resume states (training.saves_state).
    Resume states: with save_last_n_steps_state = 2 x the save interval (training._common_save) sd-scripts keeps the
    states of the last three save steps (library/checkpoint_io.py save_and_remove_state_stepwise removes the one
    three intervals back) and writes one more at the end of the run; they stay until the user discards them."""
    # h3_image: from the training adapter of ai-toolkit (155MB, ranks not stated), a guess
    per_rank_mb = {"sdxl": 7.0, "anima": 4.5, "krea2": 20.0, "qwen_image": 36.0, "qwen_image21": 18.0, "zimage": 9.0,
                   "moss_image": 9.0, "h3_image": 10.0}[family]
    lora_mb = per_rank_mb * int(values["network_dim"])
    n_ckpt = math.ceil(values["max_train_steps"] / max(1, int(values["save_every_n_steps"]))) + 1   # 0: validate() reports it
    n_states = min(3, int(values["max_train_steps"]) // max(1, int(values["save_every_n_steps"]))) + 1
    # ai-toolkit keeps one optimizer.pt (written over at every save)
    n_states = 1 if family in AITK_FAMILIES else n_states
    state_mb = 0 if family in ("krea2", "qwen_image", "qwen_image21", "zimage") or "copy_steps" in values else lora_mb * 3 * n_states
    cache_mb = {"sdxl": 600, "anima": 800, "krea2": 3000, "qwen_image": 3000, "qwen_image21": 3000, "zimage": 1500,
                "moss_image": 2000, "h3_image": 4000}[family]
    if "copy_steps" in values:   # texture LoRA from image pairs: a merged base model (fp16) lives in the run until it ends
        cache_mb += 7200 + 600
    return round((lora_mb * n_ckpt + state_mb + cache_mb) / 1024 + 1.0, 1)
