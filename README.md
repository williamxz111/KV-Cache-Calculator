# KV Cache Calculator

本地纯前端工具，用于估算大模型推理时 KV Cache 显存/内存占用。

## 如何运行

### 方法 1：直接打开
双击 `index.html` 即可在浏览器中运行。

### 方法 2：本地服务器
在项目目录下执行：
```bash
python -m http.server 8080
```
然后在浏览器访问 `http://localhost:8080`。

## 计算公式

核心公式：

```
kv_per_layer_per_token         = 2 × kvHeads × headDim × bytes_per_element
kv_per_token_all_eff_layers    = 2 × effectiveKvLayers × kvHeads × headDim × bytes_per_element
total_kv_cache                 = batch_size × cached_tokens × kv_per_token_all_eff_layers
```

**关键点：**
- `2` 表示 Key 和 Value 两份缓存
- GQA/MQA 模型使用 `kvHeads` 计算，而非 `attentionHeads`
- `headDim` 优先使用模型配置里的显式字段；只有为空时才用 `hiddenSize / attentionHeads` 自动推导
- `effectiveKvLayers` 取决于计算口径：
  - **Hybrid 精确口径**：`effectiveKvLayers = kvCacheLayers`（只计算 full attention 层）
  - **保守全层口径**：`effectiveKvLayers = layers`（假设所有层都有标准 KV Cache）

## 计算口径说明

| 口径 | effectiveKvLayers | 适用场景 |
|------|------------------|----------|
| Hybrid 精确口径 | `kvCacheLayers` | hybrid attention 模型（如 Qwen3.5），只计算 full attention 层的标准 KV Cache |
| 保守全层口径 | `layers` | 粗略保守估算，假设每层都有标准 KV Cache |

对普通 full attention 模型（如 Qwen3-32B），两种口径结果相同（因为 `kvCacheLayers = layers`）。
对 hybrid attention 模型（如 Qwen3.5-27B），保守全层口径结果会更大。

## 内置模型

1. **Qwen3-8B** — layers: 36, kvCacheLayers: 36, kvHeads: 8, headDim: 128
2. **Qwen3-32B** — layers: 64, kvCacheLayers: 64, kvHeads: 8, headDim: 128
3. **Llama-3.1-8B** — layers: 32, kvCacheLayers: 32, kvHeads: 8, headDim: 128
4. **DeepSeek-R1-Distill-Qwen-32B** — layers: 64, kvCacheLayers: 64, kvHeads: 8, headDim: 128
5. **Qwen3.5-27B** — layers: 64, kvCacheLayers: 16, kvHeads: 4, headDim: 256 (Hybrid Attention)
6. **Qwen3.5-35B-A3B** — layers: 40, kvCacheLayers: 10, kvHeads: 2, headDim: 256 (MoE + Hybrid Attention)
7. **Qwen3.6-35B-A3B** — layers: 40, kvCacheLayers: 10, kvHeads: 2, headDim: 256 (MoE + Hybrid Attention)
8. **Custom Model** — 支持手动创建、从 config.json 导入

## 精度字节数

| 精度 | 每元素字节数 |
|------|------------|
| fp32 | 4 bytes |
| bf16 | 2 bytes |
| fp16 | 2 bytes |
| fp8  | 1 byte |
| int8 | 1 byte |
| int4 | 0.5 bytes |

## 自定义模型功能

### 方式 1：手动创建
选择 Custom Model 后，填写模型名称、参数量、架构、层数、KV Cache Layers、hidden size、attention heads、KV heads、head dim 等字段，点击"保存为自定义模型"。

### 方式 2：从 config.json 导入
1. 选择 Custom Model
2. 在"从 config.json 导入"区域粘贴 Hugging Face / ModelScope 的 config.json
3. 点击"解析 config.json"
4. 自动解析字段并填入表单
5. 确认无误后点击"保存为自定义模型"

解析逻辑：
- 如果存在 `text_config`，优先使用 `config.text_config`
- 字段映射：`num_hidden_layers` → layers, `hidden_size` → hiddenSize, `num_attention_heads` → attentionHeads, `num_key_value_heads` → kvHeads, `head_dim` → headDim
- `kvCacheLayers` 推导：优先检查 `layer_types` 数组中 `full_attention` 的数量；其次用 `ceil(layers / full_attention_interval)`；否则等于 `layers`

自定义模型保存在 localStorage 中，刷新页面后仍然存在。支持删除和覆盖同名模型。

## 核验样例

### 样例 1：Qwen3-32B / fp16 / 1 token / Hybrid 精确口径

```
layers=64, kvCacheLayers=64, kvHeads=8, headDim=128, bytes=2
因为 kvCacheLayers = layers，两种口径结果相同
per_layer_per_token = 2 × 8 × 128 × 2 = 4096 B = 4 KiB
per_token_all = 4096 × 64 = 262144 B = 256 KiB
total = 256 KiB
```

### 样例 2：Qwen3-32B / fp16 / 32768 tokens

```
total = 2 × 64 × 8 × 128 × 2 × 32768
      = 8589934592 B = 8 GiB
```

### 样例 3：Qwen3.5-35B-A3B / fp16 / 1 token / Hybrid 精确口径

```
layers=40, kvCacheLayers=10, kvHeads=2, headDim=256, bytes=2
effectiveKvLayers = 10
per_layer = 2 × 2 × 256 × 2 = 2048 B = 2 KiB
per_token = 2048 × 10 = 20480 B = 20 KiB
total = 20 KiB
```

### 样例 4：Qwen3.5-35B-A3B / fp16 / 1 token / 保守全层口径

```
layers=40, kvCacheLayers=10, kvHeads=2, headDim=256, bytes=2
effectiveKvLayers = layers = 40
per_layer = 2 × 2 × 256 × 2 = 2048 B = 2 KiB
per_token = 2048 × 40 = 81920 B = 80 KiB
total = 80 KiB
```

注意：如果算出 432 KB，说明公式或字段解析错误。

### 样例 5：Qwen3.5-35B-A3B / fp16 / 262144 tokens / Hybrid 精确口径

```
per_token = 20 KiB
total = 20 KiB × 262144 = 5368709120 B = 5 GiB
```

### 样例 6：Qwen3.5-35B-A3B / fp16 / 262144 tokens / 保守全层口径

```
per_token = 80 KiB
total = 80 KiB × 262144 = 21474836480 B = 20 GiB
```

### 样例 7：Qwen3.5-27B / fp16 / 1 token / Hybrid 精确口径

```
layers=64, kvCacheLayers=16, kvHeads=4, headDim=256, bytes=2
effectiveKvLayers = 16
per_layer = 2 × 4 × 256 × 2 = 4096 B = 4 KiB
per_token = 4096 × 16 = 65536 B = 64 KiB
total = 64 KiB
```

### 样例 8：Qwen3.5-27B / fp16 / 1 token / 保守全层口径

```
layers=64, kvCacheLayers=16, kvHeads=4, headDim=256, bytes=2
effectiveKvLayers = layers = 64
per_layer = 2 × 4 × 256 × 2 = 4096 B = 4 KiB
per_token = 4096 × 64 = 262144 B = 256 KiB
total = 256 KiB
```

重要：Qwen3.5-27B 在保守全层口径下和 Qwen3-32B 一样是 256 KiB/token，但 Hybrid 精确口径下是 64 KiB/token。

## 已知限制

本工具只估算标准 Transformer attention KV cache，不处理：
- Sliding window attention
- Paged attention block fragmentation
- Prefix sharing
- KV compression
- Multi-head Latent Attention (MLA)
- 混合线性注意力（linear attention / recurrent state）
- Hybrid attention 中 non-full-attention 层的缓存

对于 hybrid attention 模型（如 Qwen3.5-27B），本工具只计算 full attention 层的标准 KV Cache。

## 后续可扩展项

- 支持更多模型预设
- 导出计算结果为 JSON/CSV
- 支持多 batch 对比分析
- 集成显存容量预警（根据 GPU 型号）
- 支持从 URL 加载 config.json

## 技术栈

- 纯 HTML + CSS + 原生 JavaScript
- 无任何后端依赖
- 无任何构建工具
- 支持 localStorage 保存用户配置和自定义模型
