/* Modular UI panels separated from app.js:
 * - Post-Hoc EMA merging panel in the Results tab (drawEmaPanel)
 * - Optimizer preset quick-select buttons in Training advanced settings (drawOptimizerPresets)
 * - ComfyUI speedup (Triton + SageAttention) & Material analysis tagger panels in Settings (drawExtraSettingsPanels)
 */
"use strict";

// The share of each chosen checkpoint (oldest first) in the merge, as lora_post_hoc_ema.py computes it
// (same as ema.merge_weights).  null: sigma_rel has no solution (above 1/sqrt(12)).
function emaWeights(n, sigma, beta) {
  let g = null;
  if (sigma != null) {
    const t = sigma ** -2;
    const f = (x) => x ** 3 + 7 * x ** 2 + (16 - t) * x + (12 - t);
    const df = (x) => 3 * x ** 2 + 14 * x + (16 - t);
    g = t;   // Newton from the right of the largest root (f is convex for x > 0): converges to it
    for (let k = 0; k < 200; k++) {
      const step = f(g) / df(g);
      g -= step;
      if (!isFinite(g)) return null;
      if (Math.abs(step) < 1e-12) break;
    }
    if (g < -1e-9 || Math.abs(f(g)) > 1e-6) return null;
  }
  let w = [1, ...Array(n - 1).fill(0)];
  for (let i = 1; i < n; i++) {
    const b = g != null ? (1 - 1 / i) ** (g + 1) : beta;
    w = w.map((x) => x * b);
    w[i] += 1 - b;
  }
  return w;
}

function drawEmaPanel(run, ckpts) {
  const el = $("#r-ema");
  if (!el) return;
  // the list comes in SQL order (step, id), where the final version (step null) is first: put it last, as the
  // server's ema._sort_key does, so the newest 4 picked by default include it
  const regular = ckpts.filter((c) => c.step == null || c.step > 0)
    .sort((a, b) => (a.step == null) - (b.step == null) || (a.step ?? 0) - (b.step ?? 0) || (a.id ?? 0) - (b.id ?? 0));
  if (regular.length < 2) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  const defPaths = new Set(regular.slice(-4).map((c) => c.path));
  el.innerHTML = `<details><summary><b>Post-Hoc EMA 合成</b> <span class="muted small">（複数の途中保存 LoRA を重み平均して安定した版を作る）</span></summary>
    <div class="muted small" style="margin-top:6px">学習終盤の途中保存を複数まとめて EMA 合成すると、単一ステップのブレを抑えた安定した LoRA が得やすくなります。合成した版は「比較を追加」や「書き出し」でそのまま選べます。</div>
    <div class="row small" style="margin-top:8px;flex-wrap:wrap;gap:8px">対象（2 つ以上選択）:
      ${regular.map((c) => `<label><input type="checkbox" class="ema-ck" value="${esc(c.path)}" ${defPaths.has(c.path) ? "checked" : ""}> ${esc(ckLabel(c.step ?? "final"))}</label>`).join(" ")}</div>
    <div class="row small" style="margin-top:8px">
      方式 <select id="ema-mode"><option value="sigma">Power Function EMA（sigma_rel・推奨）</option><option value="beta">固定減衰率（beta）</option></select>
      <span id="ema-p-sigma">sigma_rel <input type="number" id="ema-sigma" value="0.25" step="0.01" min="0.005" max="0.28" style="width:76px"></span>
      <span id="ema-p-beta" hidden>beta <input type="number" id="ema-beta" value="0.5" step="0.05" min="0.1" max="0.999" style="width:76px"></span>
      <button class="primary" id="ema-go">EMA 合成を作成</button>
    </div>
    <div id="ema-w" class="small" style="margin-top:6px"></div>
    <div id="ema-out" class="small" style="margin-top:6px"></div></details>`;
  // what each chosen version contributes, before merging: a setting that leaves one version at ~100% makes a copy
  const showWeights = () => {
    const box = $("#ema-w", el);
    const picked = regular.filter((c) => $$(".ema-ck:checked", el).some((x) => x.value === c.path));
    if (picked.length < 2) { box.textContent = ""; return; }
    const isBeta = $("#ema-mode", el).value === "beta";
    const w = emaWeights(picked.length, isBeta ? null : parseFloat($("#ema-sigma", el).value),
                         parseFloat($("#ema-beta", el).value));
    if (!w || w.some((x) => !isFinite(x))) {
      box.innerHTML = `<span class="err">この値では合成できません（sigma_rel は 0.28 以下にしてください）。</span>`;
      return;
    }
    const parts = picked.map((c, i) => `${esc(ckLabel(c.step ?? "final"))} ${Math.round(w[i] * 100)}%`);
    const top = Math.max(...w);
    box.innerHTML = `合成の割合: ${parts.join(" / ")}`
      + (top >= 0.9 ? ` <span class="warntext">— ほぼ 1 つの版の複製になります。値を見直してください。</span>` : "")
      + (!isBeta ? `<div class="muted">sigma_rel 方式では、選んだ中でいちばん古い版は合成に入りません（割合 0%）。</div>` : "");
  };
  $("#ema-mode", el).onchange = (e) => {
    const isBeta = e.target.value === "beta";
    $("#ema-p-sigma", el).hidden = isBeta;
    $("#ema-p-beta", el).hidden = !isBeta;
    showWeights();
  };
  $$(".ema-ck", el).forEach((x) => x.onchange = showWeights);
  $("#ema-sigma", el).oninput = showWeights;
  $("#ema-beta", el).oninput = showWeights;
  showWeights();
  $("#ema-go", el).onclick = async (ev) => {
    const b = ev.currentTarget;
    const paths = $$(".ema-ck:checked", el).map((x) => x.value);
    if (paths.length < 2) return toast("EMA 合成には 2 つ以上の保存版を選んでください", "err");
    b.disabled = true; b.textContent = "合成中…";
    $("#ema-out", el).textContent = "";
    try {
      const mode = $("#ema-mode", el).value;
      const body = mode === "beta"
        ? { paths, mode: "beta", beta: parseFloat($("#ema-beta", el).value) }
        : { paths, mode: "sigma", sigma_rel: parseFloat($("#ema-sigma", el).value) };
      const r = await api(`/api/projects/${S.project.id}/runs/${run.id}/ema`, { body });
      toast(`${r.label} を作成しました。「比較を追加」や「書き出し」から選べます`);
      renderResults();
    } catch (err) {
      fail(err);
      if (b.isConnected) { b.disabled = false; b.textContent = "EMA 合成を作成"; }
    }
  };
}

function drawOptimizerPresets(el, plan) {
  const presets = plan.optimizer_presets || [];
  if (!presets.length) return;
  const optInput = $('[data-k="optimizer_type"]', el);
  if (!optInput) return;
  const host = optInput.closest(".field");
  if (!host) return;
  const box = document.createElement("div");
  box.className = "row small";
  box.style.cssText = "margin-top:4px;flex-wrap:wrap;gap:4px";
  box.innerHTML = `<span class="muted">候補:</span>` + presets.map((p, i) =>
    `<button type="button" class="small" data-optp="${i}" title="${esc(p.label)}">${esc(p.value.split(".").pop())}</button>`
  ).join("");
  optInput.after(box);
  $$("[data-optp]", box).forEach((btn) => btn.onclick = () => {
    const p = presets[+btn.dataset.optp];
    saveOverrides((ov) => {
      ov.optimizer_type = p.value;
      if (p.lr_scheduler != null && "lr_scheduler" in plan.values) ov.lr_scheduler = p.lr_scheduler;
      if (p.learning_rate != null && "learning_rate" in plan.values) ov.learning_rate = p.learning_rate;
      // a choice without its own LR after Prodigy (LR 1.0): that LR is out of range for the other optimizers
      // (presets.validate refuses the start above 1e-2), so it goes back to the default
      else if (p.learning_rate == null && "learning_rate" in ov && +ov.learning_rate > 1e-2) delete ov.learning_rate;
    });
  });
}

async function drawExtraSettingsPanels() {
  const spEl = $("#s-speedup");
  if (spEl) {
    try {
      const [st, pf] = await Promise.all([api("/api/comfy/speedup"), api("/api/comfy/perf")]);
      if (spEl.isConnected) {
        const ins = st.installed || pf.installed || {};
        const p = pf.perf || {};
        const running = st.state === "running";
        const attOpts = [
          ["", "標準（ComfyUI に任せる）"],
          ["pytorch", "PyTorch（SDPA）"],
          ["split", "Split"],
          ["quad", "Sub-quadratic"],
          ["sage", "SageAttention（高速・要導入）"],
          ["flash", "FlashAttention（要導入）"],
        ];
        spEl.innerHTML = `<h2>生成の高速化（ComfyUI 共通設定 / Triton・SageAttention）</h2>
          <div class="muted small">ComfyUI の共通高速化設定です。ここで設定すると、<b>画像生成</b>だけでなく <b>AI 素材生成</b> や <b>LoRA の比較評価</b> にもまとめて反映できます。</div>
          <div class="fields" style="margin-top:10px">
            <div class="field"><div class="lab"><span>アテンション（標準）</span></div>
              <select id="cp-attn">${attOpts.map(([v, label]) => {
                const off = v in ins && !ins[v];
                return `<option value="${v}" ${v === (p.attention || "") ? "selected" : ""} ${off && v !== (p.attention || "") ? "disabled" : ""}>${label}${off ? "（未導入）" : ""}</option>`;
              }).join("")}</select>
              <div class="muted small">DiT 系では SageAttention が高速です。変更すると次回生成時に ComfyUI が再起動します。</div></div>
            <div class="field"><div class="lab"><span>ComfyUI --fast 最適化</span></div>
              <select id="cp-fast">
                <option value="" ${!p.fast_mode ? "selected" : ""}>使わない（標準）</option>
                <option value="fp8" ${p.fast_mode === "fp8" ? "selected" : ""}>FP8 行列積 + cuBLAS 最適化（推奨・実験的）</option>
                <option value="all" ${p.fast_mode === "all" ? "selected" : ""}>すべて有効（--fast・実験的）</option>
              </select>
              <div class="muted small">RTX 40 / 50 系で FP8 モデルを使う際に効きます。まれに画質差や不安定化が出る場合は「使わない」に戻してください。</div></div>
            <div class="field"><div class="lab"><span>EasyCache（ステップ間キャッシュ）</span></div>
              <select id="cp-ec">
                <option value="" ${!p.easycache ? "selected" : ""}>使わない（標準）</option>
                <option value="light" ${p.easycache === "light" ? "selected" : ""}>控えめ（画質重視・threshold 0.12）</option>
                <option value="balanced" ${p.easycache === "balanced" ? "selected" : ""}>標準（バランス・threshold 0.20）</option>
                <option value="fast" ${p.easycache === "fast" ? "selected" : ""}>強め（速度重視・threshold 0.30）</option>
              </select>
              <div class="muted small">変化が小さいサンプリングステップを自動で省略します（10 ステップ未満の高速 LoRA / H3-Image 等では自動でスキップ）。</div></div>
            <div class="field"><div class="lab"><span>torch.compile（Inductor）</span></div>
              <select id="cp-compile">
                <option value="" ${p.compile !== "on" ? "selected" : ""}>使わない（標準）</option>
                <option value="on" ${p.compile === "on" ? "selected" : ""} ${!ins.triton && p.compile !== "on" ? "disabled" : ""}>使う（2 枚目以降を高速化${ins.triton ? "" : "・要 Triton"}）</option>
              </select>
              <div class="muted small">同じ解像度で連続生成するときに効きます（初回コンパイルに時間がかかります）。</div></div>
          </div>
          <label class="row small" style="margin-top:8px">
            <input type="checkbox" id="cp-all" ${p.apply_all !== false ? "checked" : ""}>
            <span>画像生成だけでなく、AI 素材生成・LoRA 比較評価にもこの高速化設定を適用する</span>
          </label>
          <hr style="border:none;border-top:1px solid var(--line);margin:12px 0">
          <div class="muted small">オプションパッケージの導入状況（ComfyUI 専用 Python 環境）:
            triton-windows: <b>${ins.triton ? "導入済み" : "未導入"}</b> ・
            sageattention: <b>${ins.sage ? "導入済み" : "未導入"}</b>
          </div>
          <div class="row" style="margin-top:8px">
            <button id="sp-both" ${running ? "disabled" : ""}>Triton + SageAttention を導入</button>
            <button id="sp-triton" class="small" ${running ? "disabled" : ""}>Triton のみ導入（torch.compile 用）</button>
            ${running ? `<span class="muted small"><span class="spin"></span> ${esc(st.message || "導入中…")}</span>` : ""}
          </div>
          ${st.state === "done" ? `<div class="small" style="margin-top:6px">${esc(st.message)}</div>` : ""}
          ${st.error ? `<div class="err small" style="margin-top:6px">${esc(st.error)}</div>` : ""}`;
        const savePerf = async () => {
          try {
            await api("/api/comfy/perf", {
              method: "PUT",
              body: {
                attention: $("#cp-attn", spEl).value,
                fast_mode: $("#cp-fast", spEl).value,
                easycache: $("#cp-ec", spEl).value,
                compile: $("#cp-compile", spEl).value,
                apply_all: $("#cp-all", spEl).checked,
              },
            });
            toast("ComfyUI 高速化設定を保存しました（次回の生成から反映されます）");
          } catch (e) { fail(e); drawExtraSettingsPanels(); }
        };
        $$("#cp-attn, #cp-fast, #cp-ec, #cp-compile, #cp-all", spEl).forEach((el) => el.onchange = savePerf);
        const go = (include_sage) => async () => {
          try {
            await api("/api/comfy/speedup/install", { body: { include_sage } });
            drawExtraSettingsPanels();
          } catch (e) { fail(e); }
        };
        if ($("#sp-both", spEl)) $("#sp-both", spEl).onclick = go(true);
        if ($("#sp-triton", spEl)) $("#sp-triton", spEl).onclick = go(false);
        if (running) pollLater("speedup", 2500, () => { if (S.route[0] === "settings") drawExtraSettingsPanels(); });
      }
    } catch { /* ignore */ }
  }

  const tgEl = $("#s-tagger");
  if (tgEl) {
    try {
      const d = await api("/api/analysis/tagger");
      if (tgEl.isConnected) {
        const cur = d.current;
        const choices = d.choices || {};
        tgEl.innerHTML = `<h2>素材の自動解析タガー</h2>
          <div class="muted small">LoRA 素材の自動判定・タグ生成に使うタガーを選びます。Camie Tagger v2 や PixAI Tagger v0.9 は「画像からプロンプト（i2t）」と同じモデルフォルダーを共用します。ここで選んだタガーは、これから素材の解析を始めるプロジェクトで使われます。すでに解析したプロジェクトは、同じ学習データの中でタグの付け方がそろうように、最初に解析したときのタガーを使い続けます。</div>
          <div class="row" style="margin-top:8px">
            <select id="s-tagger-sel">${Object.entries(choices).map(([k, v]) =>
              `<option value="${esc(k)}" ${k === cur ? "selected" : ""}>${esc(v.label)}</option>`).join("")}</select>
          </div>
          <div class="muted small" id="s-tagger-note" style="margin-top:4px">${esc((choices[cur] || {}).note || "")}</div>`;
        $("#s-tagger-sel", tgEl).onchange = async (e) => {
          const val = e.target.value;
          try {
            await api("/api/analysis/tagger", { method: "PUT", body: { tagger: val } });
            $("#s-tagger-note", tgEl).textContent = (choices[val] || {}).note || "";
            toast("素材の自動解析タガーを変更しました（これから解析を始めるプロジェクトから使われます）");
          } catch (err) { fail(err); }
        };
      }
    } catch { /* ignore */ }
  }
}
