# LoRAtelier 2026-12-09

[日本語](#日本語) | [English](#english)

---

<a id="日本語"></a>

## 日本語

今回の更新では、**LoRA 学習・画像生成の高速化**、**Post-Hoc EMA 合成などの学習品質向上機能**、**素材解析タガーの選択化**、および**各種不具合・高負荷箇所の修正**を行いました。

### 新機能・機能強化

- **Post-Hoc EMA 合成（結果画面）**
  - 学習終盤の複数の途中保存 LoRA を重み平均（Power Function EMA `sigma_rel` / 固定減衰率 `beta`）で合成し、ブレを抑えた安定した LoRA を作れるようになりました。
  - 合成した版（`EMA 合成 #1` など）は、そのまま「比較を追加」「おすすめ判定」「書き出し」の対象として選べます。
- **生成の高速化（ComfyUI 共通設定 / EasyCache / `--fast` / バッチ同時生成 / Triton・SageAttention・`torch.compile`）**
  - **設定** 画面の「生成の高速化」から、**アテンション（SageAttention 等）**・**ComfyUI `--fast` 最適化（`fp8_matrix_mult` + `cublas_ops` / すべて）**・**EasyCache（ComfyUI v0.45 標準内蔵のステップ間キャッシュ：`控えめ` / `標準` / `強め`）**・**`torch.compile`（Inductor）** を共通設定として保存でき、**画像生成**だけでなく **AI 素材生成**・**LoRA の比較評価** にもまとめて適用できるようにしました（`apply_all` で切替可、10 ステップ未満の高速 LoRA / H3-Image 等では EasyCache を自動スキップ）。
  - ComfyUI 環境（`envs\comfy`）へ `triton-windows` と `sageattention` をボタンから導入できます（初回セットアップには含めていません）。
  - **画像生成** 画面に **同時生成（バッチサイズ 1 / 2 / 4）** と詳細設定の **EasyCache / `torch.compile` 個別指定** を追加しました（元画像・参照画像・左右描き分け・H3-Image では自動で 1 枚ずつにフォールバック）。
- **学習オプティマイザー候補のワンクリック選択と整合チェック**
  - 学習タブの詳細設定「オプティマイザー」欄に、環境へ導入済みの推奨候補（`AdamW8bit`、`AdamWScheduleFree`、`Prodigy`、`ProdigyPlusScheduleFree`、`automagic` 等）のクイック選択ボタンを追加しました。選択時に相性のよい学習率・スケジューラーも自動で設定されます。
  - `Prodigy` 系の学習率（`1.0`）をバリデーションで許可するようにし、`ScheduleFree` + 減衰スケジューラーや `Prodigy` + 極小学習率の組み合わせには開始前に警告を出すようにしました。
- **勾配チェックポイント除外ブロック数（`gradient_checkpointing_skip_blocks`）**
  - `sd-scripts` v0.13.0 の Anima / MOSS-Image 学習向けに、VRAM に余裕がある GPU で学習を高速化できる詳細設定を追加しました（既定値 `0`）。
- **素材の自動解析タガー選択（Camie Tagger v2 / PixAI Tagger v0.9）**
  - **設定** 画面の「素材の自動解析タガー」から、従来の `WD14 EVA02-Large v3` に加えて `Camie Tagger v2`（約 7 万語・衣装/小物に強い・GPL-3.0）と `PixAI Tagger v0.9`（新しいキャラに強い・Apache-2.0）を選べるようになりました。
  - 「画像からプロンプト（i2t）」と同じモデルフォルダー（`models\i2t`）を共用し、解析キャッシュはタガーごとに分離して保持します。

### 高速化・負荷削減

- **連続画像生成のパイプライン化と WebSocket 再利用**: 画像生成・AI 素材生成・LoRA 比較評価において、ComfyUI との WebSocket 接続を常駐再利用して完了通知を即時受け取るようにし（比較評価の 0.15 秒ポーリング待ちを解消）、複数枚生成時に前の画像のファイル移動・DB/JSON 保存と並行して次のプロンプトを先読みキュー投入するようにしました（画質・再現性への影響なし）。
- **学習中の共有 GPU メモリ監視から PowerShell 定期起動を廃止**: 20 秒ごとに `powershell.exe` を起動していた監視処理を Windows 標準の PDH API 直接呼び出しに置換し、プロセス起動ゼロ・数ミリ秒で計測できるようにしました（学習中の CPU スパイクを解消）。
- **自然文キャプション（Qwen3-VL-4B）の VRAM 段階解放**: 解析ワーカーが CUDA 上で VLM を読み込む直前に Stage-2 モデル（SigLIP2・Faster R-CNN・ONNX セッション）を解放し、逆に Stage-2 処理時は常駐 VLM を解放するようにしました。12〜16GB VRAM 環境での OOM によるバッチ縮小を抑えます。
- **学習中の通信・ディスク I/O 削減**: 学習中の毎秒 SSE 通知では `loss_hist` 全件ではなく最新 1 点のみを差分送信し、SQLite への進捗保存を 5 秒間隔（終了時は必ず保存）に最適化しました。
- **SSE（`/api/events`）の完全非同期化とイベント配信のイベント駆動化**: 開いているタブごとにサーバーのスレッドを占有していた同期 SSE を非同期化し、アイドル時の 0.4 秒ごとの定期起床も廃止しました。
- **その他軽量化**: 「画像からプロンプト」の常時 250ms タイマーを処理中のみのオンデマンド実行へ変更、機械的チェック（`fastcheck`）の DCT 行列・IJG テーブルを事前計算化、解析ワーカーの推論を `torch.inference_mode()` 化しました。

### 不具合の修正

- **16bit グレースケール画像の白飛びと透過 PNG の黒背景化を修正**: スキャン原稿などの 16bit 白黒画像が、詳細プレビュー・マスクプレビュー・学習用データ書き出し時に真っ白になっていた不具合と、詳細プレビュー系で透過 PNG が白背景合成されず黒く出ていた不整合を修正しました。
- **学習進捗・待機キューのスレッド競合を修正**: `watch_vram`・学習ログ読み取り・`/api/status` が同時に進捗辞書や待機キューへアクセスしてエラーになり得る競合をロック保護しました。
- **MiniMax H3-Image（`ai-toolkit`）途中保存の判定漏れを修正**: 2 回目以降の保存で `optimizer.pt` の上書きが完了する前に DB 上の再開ステップが更新され得る不具合を修正しました。
- **`sd-scripts` v0.13.0 対応に伴うテスト修復と内部整理**: Anima 2.9B テストの現行エンジン仕様への追従、FastAPI ルーター（`routes_extra.py`）およびフロントエンド JS（`extra_ui.js`）の部分分割、Pillow 13 向け非推奨引数警告の解消を行いました。

### 確認したこと・未検証の事項

- **確認済み**: 自動テスト全 707 件合格（`707 passed, 1 skipped`、うち新規回帰テスト 16 件および同梱 `lora_post_hoc_ema.py` の実スクリプト結合テストを含む）。JavaScript 構文チェック（`node --check`）および Windows PDH API による共有 GPU メモリ取得を確認済み。
- **未検証**: 実 GPU・実モデルでの `SageAttention` / `torch.compile` / `EasyCache` / `--fast` / バッチ同時生成の実測、Camie v2 / PixAI での実素材解析、Anima / MOSS-Image での `gradient_checkpointing_skip_blocks` 実学習、実ブラウザーでの新パネル操作確認。

---

<a id="english"></a>

## English

This release focuses on **faster image generation and LoRA training workflows**, **Post-Hoc EMA checkpoint merging**, **selectable material-analysis taggers**, and **stability / overhead fixes**.

### Highlights & New Features

- **Post-Hoc EMA Merging (Results Tab)**: Merge two or more saved LoRA checkpoints from the same training run using Power Function EMA (`sigma_rel`) or fixed decay (`beta`) via the bundled `lora_post_hoc_ema.py`. Merged outputs (`EMA 合成 #1`, etc.) work directly in comparisons, recommendations, and export.
- **ComfyUI Speedups (Global Perf Settings / `EasyCache` / `--fast` / Batch Generation / Triton & SageAttention & `torch.compile`)**: Added global ComfyUI performance controls in **Settings** (`attention`, `--fast fp8_matrix_mult cublas_ops`, built-in `EasyCache` step caching, and `torch.compile`) that can be applied across Image Generation, AI Material Generation, and LoRA Comparisons, plus a one-click installer for `triton-windows` and `sageattention`, and opt-in `batch_size` (1 / 2 / 4) parallel generation on the Image Generation page.
- **Optimizer Presets & Validation**: Added curated optimizer quick-picks (`AdamW8bit`, `AdamWScheduleFree`, `Prodigy`, `ProdigyPlusScheduleFree`, `automagic`, etc.) in Training advanced settings with automatic LR/scheduler defaults and preflight warnings for mismatched combinations.
- **Partial Gradient Checkpointing (`gradient_checkpointing_skip_blocks`)**: Exposed for Anima and MOSS-Image (`sd-scripts` v0.13.0) to trade spare VRAM for faster training steps (default `0`).
- **Selectable Material Analysis Taggers**: Choose between `WD14 EVA02-Large v3` (default), `Camie Tagger v2` (GPL-3.0), and `PixAI Tagger v0.9` (Apache-2.0) in **Settings**, sharing `models\i2t` with the bundled i2t tool while keeping analysis caches isolated per tagger.

### Performance & Overhead Reduction

- Reused a persistent ComfyUI `/ws` WebSocket across consecutive prompts (eliminating per-image handshakes and 150 ms comparison polling waits) and added 1-step lookahead prompt pipelining to overlap disk/DB/JSON writes with the next GPU generation pass (zero quality impact).
- Replaced the 20-second `powershell.exe` spawn for Windows shared GPU memory monitoring with direct Windows PDH API (`pdh.dll`) calls (zero subprocess spawning, millisecond latency).
- Added staged VRAM handoff in `analysis_worker.py` (releases Stage-2 models before loading `Qwen3-VL-4B`, and vice versa) to prevent OOM batch shrinking on 12–16 GB GPUs.
- Switched training SSE updates to incremental `loss_point` delivery and throttled SQLite progress writes to every 5 seconds.
- Converted `/api/events` (SSE) to fully async streaming and switched `events.py` image-change coalescing to event-driven waking (zero idle wakeups).
- Changed `i2t.js` progress interpolation from a permanent 250 ms timer to on-demand execution, precomputed `fastcheck.py` DCT/IJG tables, and switched worker inference to `torch.inference_mode()`.

### Bug Fixes & Maintenance

- Fixed 16-bit greyscale images clipping to solid white during training export and detail/mask/enhance previews, and aligned transparent PNG compositing onto white.
- Fixed thread-safety races on `Job.progress` and `runner.jobs` across monitoring, training, and `/api/status`.
- Fixed `ai-toolkit` (`optimizer.pt`) checkpoint registration so truncated in-progress overwrites are not marked complete.
- Fixed `test_anima29.py` for `sd-scripts` v0.13.0 native block counting, extracted `routes_extra.py` / `extra_ui.js`, and cleaned up Pillow 13 deprecation warnings.

### Verification

- **Verified**: Full automated test suite passes (`707 passed, 1 skipped`, including 16 new regression tests and real `lora_post_hoc_ema.py` execution). JS syntax (`node --check`) and direct Windows PDH counter queries verified.
- **Unverified**: Real GPU / real model benchmarks for `SageAttention` / `torch.compile` / `EasyCache` / `--fast` / batch generation, real material analysis with Camie v2 / PixAI, real training with `gradient_checkpointing_skip_blocks`, and interactive browser verification of the new UI panels.
