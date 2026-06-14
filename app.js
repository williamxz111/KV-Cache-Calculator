/* ============================================================
   KV Cache Calculator – app.js
   Pure vanilla JS, no dependencies.
   ============================================================ */

// ── Storage keys ───────────────────────────────────────────────
const CUSTOM_MODELS_STORAGE_KEY = "kv-cache-custom-models-v1";
const STATE_STORAGE_KEY = "kv_calc_state_v2";

// ── Precision presets (bytes per element) ──────────────────────
const PRECISION_PRESETS = {
  fp32: 4,
  bf16: 2,
  fp16: 2,
  fp8:  1,
  int8: 1,
  int4: 0.5
};

// ── Built-in model presets ─────────────────────────────────────
const BUILTIN_MODELS = [
  {
    id: "qwen3-8b",
    name: "Qwen3-8B",
    paramsB: 8.2,
    activeParamsB: null,
    architecture: "Dense / GQA",
    layers: 36,
    kvCacheLayers: 36,
    hiddenSize: 4096,
    attentionHeads: 32,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 32768,
    source: "built-in",
    note: "Qwen3-8B: 36 layers, 32 Q heads, 8 KV heads, 32K native context."
  },
  {
    id: "qwen3-32b",
    name: "Qwen3-32B",
    paramsB: 32.8,
    activeParamsB: null,
    architecture: "Dense / GQA",
    layers: 64,
    kvCacheLayers: 64,
    hiddenSize: 5120,
    attentionHeads: 64,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 32768,
    source: "built-in",
    note: "Qwen3-32B: 64 layers, 64 Q heads, 8 KV heads, 32K native context."
  },
  {
    id: "llama-3.1-8b",
    name: "Llama-3.1-8B",
    paramsB: 8,
    activeParamsB: null,
    architecture: "Dense / GQA",
    layers: 32,
    kvCacheLayers: 32,
    hiddenSize: 4096,
    attentionHeads: 32,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 131072,
    source: "built-in",
    note: "Llama-3.1-8B: 32 layers, 32 Q heads, 8 KV heads, 128K native context."
  },
  {
    id: "deepseek-r1-distill-qwen-32b",
    name: "DeepSeek-R1-Distill-Qwen-32B",
    paramsB: 32,
    activeParamsB: null,
    architecture: "Dense / GQA",
    layers: 64,
    kvCacheLayers: 64,
    hiddenSize: 5120,
    attentionHeads: 40,
    kvHeads: 8,
    headDim: 128,
    nativeContext: 131072,
    source: "built-in",
    note: "DeepSeek-R1-Distill-Qwen-32B: 64 layers, 40 Q heads, 8 KV heads, 128K native context."
  },
  {
    id: "qwen3.5-27b",
    name: "Qwen3.5-27B",
    paramsB: 27,
    activeParamsB: null,
    architecture: "Dense / Hybrid Attention / GQA",
    layers: 64,
    kvCacheLayers: 16,
    hiddenSize: 5120,
    attentionHeads: 24,
    kvHeads: 4,
    headDim: 256,
    nativeContext: 262144,
    source: "built-in",
    note: "Qwen3.5-27B uses hybrid attention. Config has 64 layers, but only every 4th layer is full attention, so standard KV cache layers are estimated as 16. Linear attention state is not included."
  },
  {
    id: "qwen3.5-35b-a3b",
    name: "Qwen3.5-35B-A3B",
    paramsB: 35,
    activeParamsB: 3,
    architecture: "MoE / Hybrid Attention / GQA",
    layers: 40,
    kvCacheLayers: 10,
    hiddenSize: 2048,
    attentionHeads: 16,
    kvHeads: 2,
    headDim: 256,
    nativeContext: 262144,
    source: "built-in",
    note: "Qwen3.5-35B-A3B is MoE + hybrid attention. Config has 40 layers, but only every 4th layer is full attention, so standard KV cache layers are estimated as 10. Linear attention state is not included."
  },
  {
    id: "qwen3.6-35b-a3b",
    name: "Qwen3.6-35B-A3B",
    paramsB: 35,
    activeParamsB: 3,
    architecture: "MoE / Hybrid Attention / GQA",
    layers: 40,
    kvCacheLayers: 10,
    hiddenSize: 2048,
    attentionHeads: 16,
    kvHeads: 2,
    headDim: 256,
    nativeContext: 262144,
    source: "built-in",
    note: "Qwen3.6-35B-A3B uses the same Qwen3.5-MoE style config shape. Standard full-attention KV cache layers are estimated as 10. Linear attention state is not included."
  }
];

// ── Custom model management ────────────────────────────────────
function loadCustomModels() {
  try {
    const raw = localStorage.getItem(CUSTOM_MODELS_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch (_) { return []; }
}

function saveCustomModels(models) {
  localStorage.setItem(CUSTOM_MODELS_STORAGE_KEY, JSON.stringify(models));
}

function getAllModels() {
  return [...BUILTIN_MODELS, ...loadCustomModels()];
}

// ── DOM references ─────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);

const modelSelect       = $("#model-select");
const customSection     = $("#custom-section");
const inputName         = $("#custom-name");
const inputLayers       = $("#input-layers");
const inputKvCacheLayers= $("#input-kv-cache-layers");
const inputHidden       = $("#input-hidden-size");
const inputAttnHeads    = $("#input-attn-heads");
const inputKvHeads      = $("#input-kv-heads");
const inputHeadDim      = $("#input-head-dim");
const inputParamsB      = $("#input-params-b");
const inputActiveParamsB= $("#custom-active-params");
const inputArch         = $("#custom-arch");
const inputNativeCtx    = $("#custom-native-context");
const inputNote         = $("#custom-note");
const configTextarea    = $("#config-json-input");
const inputBatch        = $("#input-batch");
const inputCached       = $("#input-cached-tokens");
const precisionSelect   = $("#precision-select");
const resultsDiv        = $("#results");
const errorDiv          = $("#error-msg");
const btnCopy           = $("#btn-copy");
const btnReset          = $("#btn-reset");
const btnSaveCustom     = $("#btn-save-custom");
const btnCopyAsCustom   = $("#btn-copy-as-custom");
const btnClearCustom    = $("#btn-clear-custom");
const btnDeleteCustom   = $("#btn-delete-custom");
const btnParseConfig    = $("#btn-parse-config");
const btnApplyCustom    = $("#btn-apply-custom");
const calcModeSelect   = $("#calc-mode-select");
const customHint        = $("#custom-hint");

// ── Pending custom model (parsed / form-ed but not yet saved) ──
let _pendingCustomModel = null;

// Model info card elements
const infoName      = $("#info-name");
const infoParams    = $("#info-params");
const infoActiveP   = $("#info-active-params");
const infoArch      = $("#info-arch");
const infoLayers    = $("#info-layers");
const infoKvLayers  = $("#info-kv-layers");
const infoHidden    = $("#info-hidden");
const infoAttn      = $("#info-attn");
const infoKv        = $("#info-kv");
const infoHeadDim   = $("#info-headdim");
const infoCtx       = $("#info-ctx");
const hybridWarning = $("#hybrid-warning");

// ── Helpers ────────────────────────────────────────────────────
function formatBytes(bytes) {
  if (!isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return bytes.toFixed(2) + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + " KiB";
  if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(2) + " MiB";
  return (bytes / (1024 * 1024 * 1024)).toFixed(2) + " GiB";
}

function getEffectiveModel() {
  const id = modelSelect.value;
  if (id === "__custom_new__") {
    // Use pending custom model if available, otherwise build from form
    if (_pendingCustomModel && _pendingCustomModel.layers > 0) {
      return _pendingCustomModel;
    }
    // Try to build from current form values
    const formModel = readCustomForm();
    if (formModel.layers > 0 && formModel.kvHeads > 0 && formModel.headDim > 0) {
      return { ...formModel, id: "__custom_new__", source: "custom-new", name: formModel.name || "Custom (unsaved)" };
    }
    // Nothing usable – return a minimal placeholder
    return { id: "__custom_new__", name: "Custom (unsaved)", source: "custom-new", layers: 0, kvCacheLayers: 0, kvHeads: 0, headDim: 0, hiddenSize: 0, attentionHeads: 0, paramsB: 0, activeParamsB: null, architecture: "", nativeContext: 0, note: "" };
  }
  const all = getAllModels();
  return all.find(m => m.id === id) || BUILTIN_MODELS[0];
}

// ── Placeholder for "create custom model" ──────────────────────
const CUSTOM_PLACEHOLDER = {
  id: "__custom_new__",
  name: "— 创建自定义模型 —",
  paramsB: 0,
  activeParamsB: null,
  architecture: "",
  layers: 0,
  kvCacheLayers: 0,
  hiddenSize: 0,
  attentionHeads: 0,
  kvHeads: 0,
  headDim: 0,
  nativeContext: 0,
  source: "custom-new",
  note: ""
};

// ── Populate model select ──────────────────────────────────────
function populateModelSelect() {
  const currentVal = modelSelect.value;
  modelSelect.innerHTML = "";
  const all = getAllModels();

  // Built-in models first
  BUILTIN_MODELS.forEach(m => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.name;
    modelSelect.appendChild(opt);
  });

  // Separator: custom models section
  const customModels = loadCustomModels();
  if (customModels.length > 0) {
    const group = document.createElement("optgroup");
    group.label = "自定义模型";
    customModels.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.name;
      group.appendChild(opt);
    });
    modelSelect.appendChild(group);
  }

  // Always add the "create new" entry at the end
  const opt = document.createElement("option");
  opt.value = CUSTOM_PLACEHOLDER.id;
  opt.textContent = "➕ " + CUSTOM_PLACEHOLDER.name;
  modelSelect.appendChild(opt);

  // Restore selection
  if (currentVal) {
    const allIds = [...all.map(m => m.id), CUSTOM_PLACEHOLDER.id];
    if (allIds.includes(currentVal)) {
      modelSelect.value = currentVal;
    }
  }
}

// ── Core calculation ───────────────────────────────────────────
function calculate() {
  errorDiv.textContent = "";
  errorDiv.style.display = "none";

  const model = getEffectiveModel();
  const precision = precisionSelect.value;
  const bytesPerElement = PRECISION_PRESETS[precision];
  const batchSize = parseInt(inputBatch.value) || 1;
  const cachedTokens = parseInt(inputCached.value) || 0;
  const calcMode = calcModeSelect ? calcModeSelect.value : "hybrid";

  const { layers, kvCacheLayers, kvHeads, headDim, hiddenSize, attentionHeads, paramsB, activeParamsB, architecture, name } = model;

  // Validate
  if (!layers || layers <= 0 || !kvCacheLayers || kvCacheLayers <= 0 || !kvHeads || kvHeads <= 0 || !headDim || headDim <= 0) {
    showError("模型参数无效：layers、kvCacheLayers、kvHeads、headDim 必须 > 0。");
    clearResults();
    updateInfoCard(model);
    return;
  }

  // ── Formulas ──
  let effectiveHeadDim = headDim;
  if (!effectiveHeadDim && hiddenSize && attentionHeads) {
    effectiveHeadDim = hiddenSize / attentionHeads;
  }

  // Determine effective KV layers based on calculation mode
  const isHybrid = kvCacheLayers < layers;
  const effectiveKvLayers = (calcMode === "all_layers") ? layers : kvCacheLayers;

  // Per KV-cache-layer, per-token KV cache (both K and V)
  const kvPerLayerPerToken = 2 * kvHeads * effectiveHeadDim * bytesPerElement;

  // All effective KV layers, per-token KV cache
  const kvPerTokenAllEffLayers = 2 * effectiveKvLayers * kvHeads * effectiveHeadDim * bytesPerElement;

  // Total KV cache for the batch
  const totalKvCache = batchSize * cachedTokens * kvPerTokenAllEffLayers;

  // Per effective KV-layer total (all tokens, batch)
  const perLayerTotalKv = batchSize * cachedTokens * kvPerLayerPerToken;

  // Single Key/Value vector per layer per token
  const singleKVPerLayerPerToken = kvHeads * effectiveHeadDim * bytesPerElement;

  // ── Model weight estimation ──
  const weightFp16 = paramsB > 0 ? paramsB * 2 : 0;
  const weightFp8  = paramsB > 0 ? paramsB * 1 : 0;
  const weightInt4 = paramsB > 0 ? paramsB * 0.5 : 0;

  // ── Update info card ──
  updateInfoCard(model);

  // ── Mode description ──
  const modeLabel = calcMode === "all_layers" ? "保守全层口径" : "Hybrid 精确口径";
  const modeLabelEn = calcMode === "all_layers" ? "All-layers conservative" : "Hybrid precise";

  // ── Mode tip ──
  let modeTip = "";
  if (isHybrid && calcMode === "hybrid") {
    modeTip = `<p><strong>当前使用 Hybrid 精确口径：</strong>只计算 full attention 层标准 KV Cache，不包含 linear attention state。</p>`;
  } else if (isHybrid && calcMode === "all_layers") {
    modeTip = `<p><strong>当前使用保守全层口径：</strong>假设所有层都有标准 KV Cache，因此结果会高于 Hybrid 精确口径。</p>`;
  }

  // ── Render results ──
  let hybridSection = "";
  if (isHybrid) {
    const nonKvLayers = layers - kvCacheLayers;
    hybridSection = `
      <div class="result-card">
        <h3>Hybrid Attention 层数分析</h3>
        <table class="result-table">
          <tr><td>Total Layers</td><td>${layers}</td></tr>
          <tr><td>KV Cache Layers</td><td>${kvCacheLayers}</td></tr>
          <tr><td>Effective KV Layers</td><td>${effectiveKvLayers}</td></tr>
          <tr><td>Non-KV / Linear Attention Layers</td><td>${nonKvLayers}</td></tr>
        </table>
      </div>`;
  }

  const html = `
    <div class="result-card highlight">
      <h3>Batch 总 KV Cache</h3>
      <div class="result-big">${formatBytes(totalKvCache)}</div>
    </div>

    <div class="result-card">
      <h3>计算参数</h3>
      <table class="result-table">
        <tr><td>计算口径</td><td>${modeLabel} (${modeLabelEn})</td></tr>
        <tr><td>Total Layers</td><td>${layers}</td></tr>
        <tr><td>KV Cache Layers</td><td>${kvCacheLayers}</td></tr>
        <tr><td>Effective KV Layers</td><td>${effectiveKvLayers}</td></tr>
        <tr><td>KV Heads</td><td>${kvHeads}</td></tr>
        <tr><td>Head Dim</td><td>${effectiveHeadDim}</td></tr>
        <tr><td>Precision</td><td>${precision}, ${bytesPerElement} bytes</td></tr>
        <tr><td>Cached Tokens</td><td>${cachedTokens.toLocaleString()}</td></tr>
        <tr><td>Batch Size</td><td>${batchSize}</td></tr>
      </table>
    </div>

    <div class="result-grid">
      <div class="result-card">
        <h3>每个 KV layer 每 token</h3>
        <div class="result-value">${formatBytes(kvPerLayerPerToken)}</div>
      </div>
      <div class="result-card">
        <h3>每 token 全 effective KV layers</h3>
        <div class="result-value">${formatBytes(kvPerTokenAllEffLayers)}</div>
      </div>
      <div class="result-card">
        <h3>单请求 KV Cache<br><small>(all tokens)</small></h3>
        <div class="result-value">${formatBytes(cachedTokens * kvPerTokenAllEffLayers)}</div>
      </div>
      <div class="result-card">
        <h3>单个 Key 每层每 token</h3>
        <div class="result-value">${formatBytes(singleKVPerLayerPerToken)}</div>
      </div>
      <div class="result-card">
        <h3>单个 Value 每层每 token</h3>
        <div class="result-value">${formatBytes(singleKVPerLayerPerToken)}</div>
      </div>
    </div>

    ${hybridSection}

    ${paramsB > 0 ? `
    <div class="result-card">
      <h3>模型权重估算</h3>
      <table class="result-table">
        <tr><td>fp16 / bf16</td><td>${weightFp16.toFixed(1)} GB</td></tr>
        <tr><td>fp8 / int8</td><td>${weightFp8.toFixed(1)} GB</td></tr>
        <tr><td>int4</td><td>${weightInt4.toFixed(1)} GB</td></tr>
      </table>
    </div>` : ""}

    <div class="result-card explanation">
      <h3>计算说明</h3>
      <p><strong>公式：</strong></p>
      <pre>kv_per_layer_per_token         = 2 × kvHeads × headDim × bytes_per_element
kv_per_token_all_eff_layers    = 2 × effectiveKvLayers × kvHeads × headDim × bytes_per_element
total_kv_cache                 = batch_size × cached_tokens × kv_per_token_all_eff_layers</pre>
      <p><strong>代入当前值：</strong></p>
      <pre>effectiveKvLayers=${effectiveKvLayers}${isHybrid && calcMode === "hybrid" ? " (kvCacheLayers, 非全部 layers)" : isHybrid && calcMode === "all_layers" ? " (= layers, 保守估计)" : ""}, kvHeads=${kvHeads}, headDim=${effectiveHeadDim}, precision=${precision} (${bytesPerElement} B)
batch=${batchSize}, cached_tokens=${cachedTokens}</pre>
      <pre>每个 KV layer 每 token    = 2 × ${kvHeads} × ${effectiveHeadDim} × ${bytesPerElement} = ${kvPerLayerPerToken} B = ${formatBytes(kvPerLayerPerToken)}
每 token 全 eff layers    = ${kvPerLayerPerToken} × ${effectiveKvLayers} = ${kvPerTokenAllEffLayers} B = ${formatBytes(kvPerTokenAllEffLayers)}
单请求 KV Cache           = ${cachedTokens} × ${kvPerTokenAllEffLayers} = ${cachedTokens * kvPerTokenAllEffLayers} B = ${formatBytes(cachedTokens * kvPerTokenAllEffLayers)}
Batch 总计               = ${batchSize} × ${cachedTokens} × ${kvPerTokenAllEffLayers} = ${totalKvCache} B = ${formatBytes(totalKvCache)}</pre>
      <p><strong>为什么用 kvHeads 而不是 attentionHeads？</strong><br>
      在 GQA / MQA 架构中，多个 Q heads 共享同一组 KV heads。KV Cache 大小只取决于 KV heads 数量。</p>
      ${modeTip}
    </div>
  `;

  resultsDiv.innerHTML = html;
  resultsDiv.style.display = "block";
  saveState();
}

function showError(msg) {
  errorDiv.textContent = msg;
  errorDiv.style.display = "block";
}

function clearResults() {
  resultsDiv.innerHTML = "";
  resultsDiv.style.display = "none";
}

function updateInfoCard(model) {
  const { name, paramsB, activeParamsB, architecture, layers, kvCacheLayers, hiddenSize, attentionHeads, kvHeads, headDim, nativeContext } = model;

  infoName.textContent       = name || "—";
  infoArch.textContent       = architecture || "—";
  infoLayers.textContent     = layers || "—";
  infoKvLayers.textContent   = kvCacheLayers || "—";
  infoHidden.textContent     = hiddenSize || "—";
  infoAttn.textContent       = attentionHeads || "—";
  infoKv.textContent         = kvHeads || "—";
  infoHeadDim.textContent    = headDim || "—";
  infoCtx.textContent        = nativeContext ? nativeContext.toLocaleString() : "—";

  if (activeParamsB != null && activeParamsB > 0) {
    infoParams.textContent = paramsB + " B (total)";
    infoActiveP.textContent = activeParamsB + " B (active)";
    infoActiveP.parentElement.style.display = "flex";
  } else {
    infoParams.textContent = paramsB ? paramsB + " B" : "—";
    infoActiveP.parentElement.style.display = "none";
  }

  // Hybrid attention warning
  if (kvCacheLayers < layers) {
    hybridWarning.style.display = "block";
  } else {
    hybridWarning.style.display = "none";
  }
}

// ── Model select change handler ────────────────────────────────
function onModelChange() {
  const id = modelSelect.value;
  const isNewCustom = id === "__custom_new__";

  if (isNewCustom) {
    // Show custom form
    customSection.style.display = "block";
    btnDeleteCustom.style.display = "none";
    // If no form data yet, clear the form
    if (!_pendingCustomModel) {
      clearCustomForm();
    }
    // Calculate using form / pending values
    showCustomHint("自定义模型表单已显示。填写参数后点击“使用该配置立即计算”，或保存后从下拉框选择。");
    calculate();
  } else {
    _pendingCustomModel = null;
    hideCustomHint();
    const model = getEffectiveModel();
    const isCustom = model.source === "custom";
    customSection.style.display = isCustom ? "block" : "none";
    btnDeleteCustom.style.display = isCustom ? "inline-block" : "none";
    if (isCustom) {
      fillCustomForm(model);
    }
    calculate();
  }
}

// ── Copy results (structured summary) ──────────────────────────
function copyResults() {
  const model = getEffectiveModel();
  const calcMode = calcModeSelect ? calcModeSelect.value : "hybrid";
  const precision = precisionSelect.value;
  const bytesPerElement = PRECISION_PRESETS[precision];
  const batchSize = parseInt(inputBatch.value) || 1;
  const cachedTokens = parseInt(inputCached.value) || 0;
  const isHybrid = model.kvCacheLayers < model.layers;
  const effectiveKvLayers = (calcMode === "all_layers") ? model.layers : model.kvCacheLayers;
  const kvPerTokenAllEffLayers = 2 * effectiveKvLayers * model.kvHeads * model.headDim * bytesPerElement;
  const totalKvCache = batchSize * cachedTokens * kvPerTokenAllEffLayers;
  const modeLabelEn = calcMode === "all_layers" ? "All-layers conservative" : "Hybrid precise";

  const lines = [
    "Model: " + model.name,
    "Mode: " + modeLabelEn,
    "Total Layers: " + model.layers,
    "KV Cache Layers: " + model.kvCacheLayers,
    "Effective KV Layers: " + effectiveKvLayers,
    "KV Heads: " + model.kvHeads,
    "Head Dim: " + model.headDim,
    "Precision: " + precision + ", " + bytesPerElement + " bytes",
    "Cached Tokens: " + cachedTokens.toLocaleString(),
    "Batch Size: " + batchSize,
    "KV Cache: " + formatBytes(totalKvCache)
  ];
  if (isHybrid) {
    lines.push("Non-KV / Linear Attention Layers: " + (model.layers - model.kvCacheLayers));
  }

  const text = lines.join("\n");
  navigator.clipboard.writeText(text).then(() => {
    btnCopy.textContent = "已复制!";
    setTimeout(() => { btnCopy.textContent = "复制结果"; }, 1500);
  }).catch(() => {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    btnCopy.textContent = "已复制!";
    setTimeout(() => { btnCopy.textContent = "复制结果"; }, 1500);
  });
}

// ── Reset defaults ─────────────────────────────────────────────
function resetDefaults() {
  modelSelect.value = "qwen3-32b";
  precisionSelect.value = "fp16";
  inputBatch.value = 1;
  inputCached.value = 4096;
  if (calcModeSelect) calcModeSelect.value = "hybrid";
  customSection.style.display = "none";
  btnDeleteCustom.style.display = "none";
  localStorage.removeItem(STATE_STORAGE_KEY);
  populateModelSelect();
  modelSelect.value = "qwen3-32b";
  calculate();
}

// ── Custom model form helpers ──────────────────────────────────
function fillCustomForm(model) {
  inputName.value          = model.name || "";
  inputParamsB.value       = model.paramsB || "";
  inputActiveParamsB.value = model.activeParamsB || "";
  inputArch.value          = model.architecture || "";
  inputLayers.value        = model.layers || "";
  inputKvCacheLayers.value = model.kvCacheLayers || "";
  inputHidden.value        = model.hiddenSize || "";
  inputAttnHeads.value     = model.attentionHeads || "";
  inputKvHeads.value       = model.kvHeads || "";
  inputHeadDim.value       = model.headDim || "";
  inputNativeCtx.value     = model.nativeContext || "";
  inputNote.value          = model.note || "";
}

function readCustomForm() {
  let headDim = parseInt(inputHeadDim.value) || 0;
  const hiddenSize = parseInt(inputHidden.value) || 0;
  const attentionHeads = parseInt(inputAttnHeads.value) || 0;
  if (headDim === 0 && hiddenSize > 0 && attentionHeads > 0) {
    headDim = hiddenSize / attentionHeads;
  }
  const activeP = parseFloat(inputActiveParamsB.value);
  return {
    name: inputName.value.trim(),
    paramsB: parseFloat(inputParamsB.value) || 0,
    activeParamsB: (isNaN(activeP) || activeP <= 0) ? null : activeP,
    architecture: inputArch.value.trim() || "Custom",
    layers: parseInt(inputLayers.value) || 0,
    kvCacheLayers: parseInt(inputKvCacheLayers.value) || parseInt(inputLayers.value) || 0,
    hiddenSize: hiddenSize,
    attentionHeads: attentionHeads,
    kvHeads: parseInt(inputKvHeads.value) || 0,
    headDim: headDim,
    nativeContext: parseInt(inputNativeCtx.value) || 0,
    note: inputNote.value.trim()
  };
}

function validateCustomModel(m) {
  if (!m.name) return "模型名称不能为空。";
  if (m.layers <= 0) return "Layers 必须 > 0。";
  if (m.kvCacheLayers <= 0) return "KV Cache Layers 必须 > 0。";
  if (m.kvCacheLayers > m.layers) return "KV Cache Layers 不能大于总 Layers。";
  if (m.kvHeads <= 0) return "KV Heads 必须 > 0。";
  if (m.headDim <= 0) return "Head Dim 必须 > 0。";
  if (m.paramsB <= 0) return "参数量必须 > 0。";
  return null;
}

function applyCustomForm() {
  const data = readCustomForm();
  // Light validation (don't require name or paramsB for immediate calc)
  if (data.layers <= 0 || data.kvCacheLayers <= 0 || data.kvHeads <= 0 || data.headDim <= 0) {
    showError("请填写有效的 layers、kvCacheLayers、kvHeads、headDim（必须 > 0）后再应用。");
    return;
  }
  _pendingCustomModel = {
    ...data,
    id: "__custom_new__",
    source: "custom-new",
    name: data.name || "Custom (unsaved)"
  };
  hideCustomHint();
  calculate();
}

function saveCustomModel() {
  const data = readCustomForm();
  const err = validateCustomModel(data);
  if (err) { showError(err); return; }

  const customs = loadCustomModels();
  const id = "custom-" + Date.now();
  const model = { ...data, id, source: "custom" };

  // Check duplicate name
  const existing = customs.findIndex(m => m.name === data.name);
  if (existing >= 0) {
    if (!confirm("已存在同名自定义模型 \"" + data.name + "\"，是否覆盖？")) return;
    model.id = customs[existing].id;
    customs[existing] = model;
  } else {
    customs.push(model);
  }

  saveCustomModels(customs);
  _pendingCustomModel = null;
  hideCustomHint();
  populateModelSelect();
  modelSelect.value = model.id;
  onModelChange();
  showError(""); errorDiv.style.display = "none";
}

function copyCurrentAsCustom() {
  const model = getEffectiveModel();
  const copy = { ...model, name: model.name + " (copy)", source: "custom" };
  fillCustomForm(copy);
  customSection.style.display = "block";
}

function clearCustomForm() {
  [inputName, inputParamsB, inputActiveParamsB, inputArch, inputLayers,
   inputKvCacheLayers, inputHidden, inputAttnHeads, inputKvHeads,
   inputHeadDim, inputNativeCtx, inputNote].forEach(el => { el.value = ""; });
  _pendingCustomModel = null;
}

function showCustomHint(msg) {
  if (customHint) {
    customHint.textContent = msg;
    customHint.style.display = "block";
  }
}

function hideCustomHint() {
  if (customHint) {
    customHint.textContent = "";
    customHint.style.display = "none";
  }
}

function deleteCustomModel() {
  const id = modelSelect.value;
  const customs = loadCustomModels();
  const idx = customs.findIndex(m => m.id === id);
  if (idx < 0) return;
  if (!confirm("确定删除自定义模型 \"" + customs[idx].name + "\"？")) return;
  customs.splice(idx, 1);
  saveCustomModels(customs);
  populateModelSelect();
  modelSelect.value = BUILTIN_MODELS[0].id;
  onModelChange();
}

// ── Config.json parser ─────────────────────────────────────────
function parseConfigJson() {
  errorDiv.style.display = "none";
  const raw = configTextarea.value.trim();
  if (!raw) { showError("请粘贴 config.json 内容。"); return; }

  let config;
  try { config = JSON.parse(raw); } catch (e) { showError("JSON 解析失败：" + e.message); return; }

  // If there's text_config, use that (for multimodal models)
  const cfg = config.text_config || config;

  const layers         = cfg.num_hidden_layers || 0;
  const hiddenSize     = cfg.hidden_size || 0;
  const attentionHeads = cfg.num_attention_heads || 0;
  const kvHeads        = cfg.num_key_value_heads || attentionHeads;
  let headDim          = cfg.head_dim || (hiddenSize && attentionHeads ? hiddenSize / attentionHeads : 0);
  const nativeCtx      = cfg.max_position_embeddings || cfg.max_sequence_length || cfg.seq_length || 0;

  // kvCacheLayers derivation
  let kvCacheLayers;
  if (Array.isArray(cfg.layer_types)) {
    kvCacheLayers = cfg.layer_types.filter(t => t === "full_attention").length;
  } else if (cfg.full_attention_interval && layers) {
    kvCacheLayers = Math.ceil(layers / cfg.full_attention_interval);
  } else {
    kvCacheLayers = layers;
  }

  // Architecture
  let arch = "";
  if (config.architectures) {
    arch = config.architectures.join(", ");
  } else {
    arch = cfg.model_type || config.model_type || "";
  }
  if (cfg.num_experts) {
    arch = arch ? arch + " / MoE" : "MoE";
  }
  if (Array.isArray(cfg.layer_types) || cfg.full_attention_interval) {
    arch = arch ? arch + " / Hybrid Attention" : "Hybrid Attention";
  }

  // headDim consistency warning
  let note = "";
  if (cfg.head_dim && hiddenSize && attentionHeads) {
    const derived = hiddenSize / attentionHeads;
    if (Math.abs(cfg.head_dim - derived) > 0.01) {
      note = "Warning: head_dim=" + cfg.head_dim + " but hidden_size/attention_heads=" + derived + ". Using explicit head_dim.";
    }
  }

  fillCustomForm({
    name: cfg.model_type || config.model_type || "Parsed Model",
    paramsB: 0, // Not available in config.json
    activeParamsB: cfg.num_experts ? null : null,
    architecture: arch,
    layers: layers,
    kvCacheLayers: kvCacheLayers,
    hiddenSize: hiddenSize,
    attentionHeads: attentionHeads,
    kvHeads: kvHeads,
    headDim: headDim,
    nativeContext: nativeCtx,
    note: note
  });

  customSection.style.display = "block";
  // Auto-apply: immediately use parsed config for calculation
  applyCustomForm();
  showCustomHint("配置已解析并已应用到当前计算。如需持久保存，请点击“保存为自定义模型”。");
  if (note) showError(note);
}

// ── Persist state ──────────────────────────────────────────────
function saveState() {
  const id = modelSelect.value;
  // Don't save the placeholder as selected model
  const modelId = id === "__custom_new__" ? BUILTIN_MODELS[0].id : id;
  const state = {
    model: modelId,
    precision: precisionSelect.value,
    batch: inputBatch.value,
    cached: inputCached.value,
    calcMode: calcModeSelect ? calcModeSelect.value : "hybrid"
  };
  localStorage.setItem(STATE_STORAGE_KEY, JSON.stringify(state));
}

function loadState() {
  try {
    const raw = localStorage.getItem(STATE_STORAGE_KEY);
    if (!raw) return false;
    const s = JSON.parse(raw);
    if (s.batch) inputBatch.value = s.batch;
    if (s.cached) inputCached.value = s.cached;
    if (s.precision) precisionSelect.value = s.precision;
    if (s.calcMode && calcModeSelect) calcModeSelect.value = s.calcMode;
    if (s.model) {
      const all = getAllModels();
      if (all.find(m => m.id === s.model)) {
        modelSelect.value = s.model;
        return true;
      }
    }
    return false;
  } catch (_) { return false; }
}

// ── Init ───────────────────────────────────────────────────────
function init() {
  populateModelSelect();

  // Event listeners
  modelSelect.addEventListener("change", onModelChange);
  precisionSelect.addEventListener("change", calculate);
  if (calcModeSelect) calcModeSelect.addEventListener("change", calculate);
  inputBatch.addEventListener("input", calculate);
  inputCached.addEventListener("input", calculate);
  btnCopy.addEventListener("click", copyResults);
  btnReset.addEventListener("click", resetDefaults);
  btnSaveCustom.addEventListener("click", saveCustomModel);
  btnCopyAsCustom.addEventListener("click", copyCurrentAsCustom);
  btnClearCustom.addEventListener("click", clearCustomForm);
  btnDeleteCustom.addEventListener("click", deleteCustomModel);
  btnParseConfig.addEventListener("click", parseConfigJson);
  btnApplyCustom.addEventListener("click", applyCustomForm);

  // Load saved state
  const loaded = loadState();
  if (loaded) {
    onModelChange();
  } else {
    modelSelect.value = "qwen3-32b";
    onModelChange();
  }
}

document.addEventListener("DOMContentLoaded", init);
