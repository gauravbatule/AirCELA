# 🧊 AirCELA — Optimized AirLLM Alternative

<p align="center">
  <strong>Fastest AirLLM-style inference engine for consumer GPUs</strong><br>
  <em>Run 7B–70B+ LLMs on GPUs with as little as 4GB VRAM</em>
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#ollama--gguf-models">Ollama / GGUF</a> •
  <a href="#cli-commands">CLI</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#api-reference">API Reference</a> •
  <a href="#troubleshooting">Troubleshooting</a>
</p>

---

## ⚡ What is AirCELA?

**AirCELA** (Compute-Efficient Layer Architecture) is a high-performance **AirLLM** alternative that lets you run models far larger than your GPU VRAM by streaming **one transformer layer at a time**.

While AirLLM pioneered the concept, AirCELA takes it to the next level with **Double-Buffer Prefetching** and **Zero-Copy Memory Mapping**, reducing the I/O bottleneck by up to 80%.

### 🚀 Why AirCELA vs AirLLM?

| Feature | AirLLM | AirCELA |
|---------|--------|---------|
| **Streaming Style** | Sequential | **Asynchronous Double-Buffered** |
| **I/O Hiding** | ❌ (GPU waits for disk) | ✅ (Prefetches while computing) |
| **Disk Access** | Standard I/O | **Zero-Copy mmap** |
| **Attention** | Standard | **Flash Attention (cuDNN fused)** |
| **Model Support** | HF only | **HF + GGUF (Ollama)** |
| **Dequantization** | Standard | **Vectorized NumPy Kernels** |
| **CLI tool** | ❌ | ✅ (`aircela chat`, `aircela bench`) |

---

## 📦 Installation

### Step 1: Clone the repo

```bash
git clone https://github.com/gauravbatule/AirCELA.git
cd AirCELA
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** This installs PyTorch, NumPy, transformers, huggingface_hub, safetensors, psutil, and accelerate.

### Step 3 (Optional): Install as a CLI tool

```bash
pip install -e .
```

This gives you the `aircela` and `cela` commands system-wide. Without this step, you can still use `python -m aircela.cli` or the Python API directly.

### Requirements

- **Python**: 3.9 or higher
- **PyTorch**: 2.0+ (CUDA support recommended for GPU inference)
- **GPU**: Any NVIDIA GPU with 4GB+ VRAM (RTX 3050, GTX 1650, etc.)
- **RAM**: 8GB+ system RAM
- **OS**: Windows 10/11, Linux, macOS

---

## 🚀 Quick Start

### Using the Python API (HuggingFace Models)

The simplest way to start — downloads the model automatically:

```python
# File: my_test.py
import sys
sys.path.insert(0, ".")  # Only needed if you didn't pip install

from aircela import CELAEngine

# Load a model (downloads automatically on first run)
engine = CELAEngine.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Generate text — tokens stream one at a time
for token in engine.generate("What is the capital of France?", max_tokens=50):
    print(token, end="", flush=True)
print()
```

Run it:

```bash
cd AirCELA
python my_test.py
```

Or use the included example:

```bash
python examples/basic_generation.py
```

---

## 🦙 Ollama / GGUF Models

AirCELA can directly load GGUF models you've already downloaded with Ollama.

### Step 1: Pull a model with Ollama

```bash
ollama pull mistral-small:22b
```

### Step 2: Run with AirCELA

```bash
# List available Ollama models on your system
python examples/ollama_inference.py

# Run a model (without tokenizer — outputs raw token IDs)
python examples/ollama_inference.py mistral-small:22b

# Run with a HuggingFace tokenizer for readable text
python examples/ollama_inference.py mistral-small:22b mistralai/Mistral-Small-Instruct-2409
```

### Using the Python API directly

```python
import sys
sys.path.insert(0, ".")

from aircela import CELAEngine

# Load a GGUF model from Ollama or a direct file path
engine = CELAEngine.from_gguf(
    "C:/Users/YourName/.ollama/models/blobs/sha256-<hash>",
    tokenizer_id="mistralai/Mistral-Small-Instruct-2409"  # optional
)

for token in engine.generate("Explain quantum computing.", max_tokens=100):
    print(token, end="", flush=True)
print()
```

> **Tip:** Run `python examples/ollama_inference.py` with no arguments to see all available Ollama models and their file paths.

---

## 🖥️ CLI Commands

> **Prerequisite:** You must install AirCELA as a package first: `pip install -e .`

### `aircela info` — Show hardware info

```bash
aircela info
```

Shows your GPU name, VRAM, RAM, and compute capability.

### `aircela chat` — Interactive chat

```bash
aircela chat -m "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
```

Options:
- `-m MODEL` — HuggingFace model ID (required)
- `-n NUM` — Max tokens to generate (default: 200)
- `-t TEMP` — Temperature 0.0–1.0 (default: 0.7)

In-chat commands: `/quit`, `/clear`, `/reset`

### `aircela run` — Single prompt generation

```bash
aircela run -m "TinyLlama/TinyLlama-1.1B-Chat-v1.0" -p "Tell me a joke"
```

Options:
- `-m MODEL` — HuggingFace model ID (required)
- `-p PROMPT` — Input prompt (required)
- `-n NUM` — Max tokens (default: 100)
- `-t TEMP` — Temperature (default: 0.7)

### `aircela bench` — Benchmark hardware

```bash
aircela bench
```

Tests RAM bandwidth, GPU bandwidth, GEMM performance, and SSD read speed.

### Without `pip install`

If you haven't installed the package, you can use the CLI via Python module:

```bash
python -m aircela.cli info
python -m aircela.cli chat -m "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
python -m aircela.cli bench
```

---

## 🏗️ How It Works

```
Token → Embed → [Layer 0 → Layer 1 → ... → Layer N] → Norm → LM Head → Token
                  ↑ GPU     ↑ prefetch next              ↑ GPU
```

1. **Only ONE transformer layer** lives in VRAM at a time
2. A background thread **prefetches the next layer** while the GPU computes the current one
3. Each layer: **Disk → Dequantize → GPU → Compute → Free VRAM → Next**
4. KV caches live on CPU RAM to save VRAM
5. This means a **70B model needs only ~500MB VRAM** per layer instead of 140GB total

---

## 🏎️ Speed Optimizations

| Optimization | What It Does |
|---|---|
| **Double-Buffer Prefetching** | Loads next layer in background while GPU computes current one. Hides 90% of disk I/O latency. |
| **Zero-Copy mmap** | OS-level memory mapping for weight files. No redundant copies. |
| **Fast GGUF Parser** | mmap-based parser reads 12GB GGUF headers in <10ms by skipping tokenizer metadata. |
| **Vectorized Dequantization** | Q4_0/Q6_K dequant uses NumPy C-extensions, 100x faster than Python loops. |
| **Flash Attention** | PyTorch `scaled_dot_product_attention` for fused cuDNN kernels. |
| **Lazy Module Loading** | Heavy imports (torch, transformers) only load when actually needed. |

---

## 📊 Supported Quantization Formats

| Format | Status | Bits | Description |
|--------|--------|------|-------------|
| F32    | ✅     | 32   | Full precision float |
| F16    | ✅     | 16   | Half precision float |
| Q4_0   | ✅     | 4    | 4-bit quantization (most common in Ollama) |
| Q4_1   | ✅     | 4    | 4-bit with minimum offset |
| Q8_0   | ✅     | 8    | 8-bit quantization |
| Q6_K   | ✅     | 6    | 6-bit K-quant (high quality) |

---

## 📖 API Reference

### `CELAEngine` — Main Inference Engine

The top-level class that orchestrates layer-by-layer inference.

#### `CELAEngine.from_pretrained(model_name)`

Load any HuggingFace model. Downloads and caches automatically.

```python
from aircela import CELAEngine
engine = CELAEngine.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
```

#### `CELAEngine.from_gguf(path, tokenizer_id=None)`

Load a GGUF model file (from Ollama or llama.cpp).

```python
engine = CELAEngine.from_gguf("/path/to/model.gguf")
# Or with a tokenizer for readable text output:
engine = CELAEngine.from_gguf("/path/to/model.gguf", tokenizer_id="org/model-name")
```

#### `engine.generate(prompt=..., input_ids=..., max_tokens=100, temperature=0.7, top_k=50, stream=True)`

Generate text. Yields tokens one by one when `stream=True`.

```python
# From a text prompt (requires tokenizer)
for token in engine.generate("Hello!", max_tokens=50):
    print(token, end="")

# From raw token IDs (no tokenizer needed)
import torch
ids = torch.tensor([[1, 4071, 28747]])
for tok in engine.generate(input_ids=ids, max_tokens=20):
    print(tok, end=" ")
```

#### `engine.reset()`

Clear KV caches to start a fresh conversation.

---

### `DeviceManager` — Hardware Auto-Detection

Detects GPU, VRAM, CPU, RAM and plans optimal layer placement.

```python
from aircela import DeviceManager

dm = DeviceManager()
print(dm.summary())
# "GPU: NVIDIA RTX 3080 | VRAM: 9.8/10.0 GB | RAM: 14.2/32.0 GB | SM 8.6"

# Plan how many layers fit in VRAM vs RAM
plan = dm.plan_layer_placement(n_layers=32, layer_size_bytes=200 * 1024**2)
# Returns: {"gpu_layers": 4, "cpu_layers": 28, "disk_layers": 0, "layer_size_mb": 200.0}
```

**Key properties:**

| Property | Description |
|---|---|
| `dm.device` | `"cuda"` or `"cpu"` |
| `dm.has_cuda` | `True` if NVIDIA GPU is available |
| `dm.gpu_name` | GPU model name string |
| `dm.vram_total` | Total VRAM in bytes |
| `dm.vram_free` | Available VRAM in bytes |
| `dm.ram_total` | Total system RAM in bytes |
| `dm.ram_free` | Available system RAM in bytes |
| `dm.is_ampere` | `True` if GPU is Ampere (SM 8.x) or newer |

---

### `LayerPrefetcher` — Double-Buffer Prefetching

Loads the next layer from disk in the background while the GPU processes the current one, hiding I/O latency.

```python
from aircela import LayerPrefetcher

prefetcher = LayerPrefetcher(max_workers=2)

for layer_idx in range(n_layers):
    # Start loading next layer in the background
    if layer_idx + 1 < n_layers:
        prefetcher.prefetch(layer_idx + 1, load_layer_fn)

    # Get current layer weights (instant if already prefetched)
    weights = prefetcher.get(layer_idx, load_layer_fn, device="cuda")

    # ... run GPU compute ...
    del weights

# Print hit/miss stats
prefetcher.print_stats()
# "Prefetcher: 31/32 hits (97%) | Avg load: 12ms | Avg xfer: 4ms"

prefetcher.shutdown()
```

**Methods:**

| Method | Description |
|---|---|
| `prefetch(idx, fn)` | Start background load of layer `idx` using `fn(idx)` |
| `get(idx, fn, device=None)` | Retrieve layer weights; transfers to GPU if `device="cuda"` |
| `clear()` | Evict all cached layers |
| `shutdown()` | Stop background worker threads |
| `hit_rate` | Float between 0–1; fraction of layers served from cache |
| `print_stats()` | Print hit rate, avg load time, avg GPU transfer time |

---

### `GGUFReader` — Fast GGUF File Parser

Reads GGUF v2/v3 files using `mmap` for zero-copy parsing, even for multi-GB files.

```python
from aircela import GGUFReader

reader = GGUFReader("/path/to/model.gguf")

# Print model summary
print(reader.summary())

# Get architecture config extracted from GGUF metadata
config = reader.get_model_config()
# {"d_model": 4096, "n_heads": 32, "n_kv_heads": 8, "n_layers": 32, ...}

# Get tensor info for layer 0
layer_tensors = reader.get_layer_tensors(0)
# {"blk.0.attn_q.weight": {"shape": (4096, 4096), "qtype": 2, ...}, ...}

# Load raw bytes for a tensor (zero-copy mmap read)
raw = reader.load_tensor_data("blk.0.attn_q.weight")

# Number of transformer layers
n = reader.get_n_layers()

# Memory footprint of a single layer
layer_bytes = reader.get_layer_size_bytes()
```

**Key attributes:**

| Attribute | Description |
|---|---|
| `reader.metadata` | Dict of GGUF metadata key-value pairs |
| `reader.tensors` | Dict mapping tensor names to `{shape, qtype, offset, size_bytes}` |

---

### `Dequantizer` — Quantized Weight Decoding

Converts raw GGUF quantized bytes into `float16` PyTorch tensors using vectorized NumPy kernels.

```python
from aircela import Dequantizer

# Dequantize a raw tensor loaded from GGUFReader
raw = reader.load_tensor_data("blk.0.attn_q.weight")
info = reader.tensors["blk.0.attn_q.weight"]
tensor = Dequantizer.dequantize(raw, shape=info["shape"], qtype=info["qtype"])
# Returns a torch.float16 tensor of the given shape
```

**Supported quantization types:**

| qtype | Name | Bits | Block size |
|---|---|---|---|
| 0 | F32 | 32 | — |
| 1 | F16 | 16 | — |
| 2 | Q4_0 | 4 | 32 values / 18 bytes |
| 3 | Q4_1 | 4+min | 32 values / 20 bytes |
| 8 | Q8_0 | 8 | 32 values / 34 bytes |
| 14 | Q6_K | 6 | 256 values / 210 bytes |

Unsupported formats return a zero tensor with a `UserWarning`.

---

### `HFModelLoader` — HuggingFace Model Loader

Downloads any HuggingFace model and provides a layer-by-layer loading interface. Supports safetensors (primary) and `.bin` (legacy) formats.

```python
from aircela.huggingface import HFModelLoader
import torch

loader = HFModelLoader("meta-llama/Llama-2-7b-hf", dtype=torch.float16)

# Architecture config (populated from HF config.json)
print(loader.config)
# {"d_model": 4096, "n_heads": 32, "n_kv_heads": 32, "d_ff": 11008, ...}

# Load weights for a single layer (returned on CPU)
layer_weights = loader.load_layer(0)
# {"model.layers.0.self_attn.q_proj.weight": Tensor, ...}

# Load base weights (embeddings, LM head, final norm)
embed  = loader.get_embed_weight()
lm_head = loader.get_lm_head_weight()
final_norm = loader.get_final_norm_weight()
```

**Methods:**

| Method | Returns | Description |
|---|---|---|
| `load_layer(idx)` | `Dict[str, Tensor]` | All weights for transformer layer `idx` (on CPU) |
| `load_embeddings()` | `Dict[str, Tensor]` | All non-layer base weights |
| `get_embed_weight()` | `Tensor` | Token embedding matrix |
| `get_lm_head_weight()` | `Tensor` | Output projection weight (tied to embed if absent) |
| `get_final_norm_weight()` | `Tensor` | Final RMSNorm weight |

---

### `CELATransformerLayer` — Single Transformer Layer

The core compute unit. Implements one full transformer block: `RMSNorm → GQA Attention (RoPE, KV cache) → RMSNorm → SwiGLU FFN`.

```python
from aircela import CELATransformerLayer
from aircela.transformer import RMSNorm, RotaryEmbedding

layer = CELATransformerLayer(
    d_model=4096,
    n_heads=32,
    n_kv_heads=8,      # GQA: 8 KV heads shared across 32 query heads
    d_ff=14336,
    head_dim=128,
)

rope = RotaryEmbedding(dim=128, max_seq_len=8192, base=10000.0)

# x: (batch, seq_len, d_model)  weights: dict of GPU tensors
output, kv_cache = layer.forward(x, weights, rope, kv_cache=None, start_pos=0)

# On the next token, pass back the kv_cache and advance start_pos
output, kv_cache = layer.forward(x_next, weights, rope, kv_cache, start_pos=seq_len)
```

**Key design:** KV caches are stored on CPU to free VRAM between layers; weights are loaded from disk/RAM one layer at a time.

---

### `RMSNorm` & `RotaryEmbedding` — Building Blocks

Low-level primitives used by `CELATransformerLayer`.

```python
from aircela.transformer import RMSNorm, RotaryEmbedding
import torch

# RMSNorm — Root Mean Square Layer Normalization
x_norm = RMSNorm.forward(x, weight, eps=1e-6)

# RotaryEmbedding — Precomputed RoPE frequency tables
rope = RotaryEmbedding(dim=128, max_seq_len=8192, base=10000.0, dtype=torch.float16)
q_rotated = rope.apply(q, start_pos=0)  # q: (B, n_heads, T, head_dim)
```

---

## 🧑‍💻 Advanced Usage

### Collect all generated tokens at once (non-streaming)

```python
engine = CELAEngine.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# stream=False returns the full decoded string in a single yield
for result in engine.generate("Summarize quantum mechanics.", max_tokens=200, stream=False):
    print(result)
```

### Multi-turn conversation

```python
engine = CELAEngine.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

for turn in ["What is photosynthesis?", "Give me a shorter explanation."]:
    print(f"User: {turn}")
    print("AI: ", end="")
    for token in engine.generate(turn, max_tokens=150):
        print(token, end="", flush=True)
    print()
    # Call reset() between turns to clear KV caches for a fresh context
    # engine.reset()  # uncomment to start fresh each turn
```

### Greedy decoding (deterministic output)

```python
for token in engine.generate("List the planets.", max_tokens=50, temperature=0.0):
    print(token, end="", flush=True)
```

### Inspect hardware before loading a model

```python
from aircela import DeviceManager

dm = DeviceManager()
print(dm.summary())

# Check if the model fits in VRAM
plan = dm.plan_layer_placement(n_layers=32, layer_size_bytes=200 * 1024**2)
print(f"GPU layers: {plan['gpu_layers']}, CPU layers: {plan['cpu_layers']}")
```

### Load and inspect a GGUF file without running inference

```python
from aircela import GGUFReader

reader = GGUFReader("/path/to/model.gguf")
print(reader.summary())
print(f"Tensors: {list(reader.tensors.keys())[:5]}")
config = reader.get_model_config()
print(f"Architecture: {config['architecture']}, Layers: {config['n_layers']}")
```

### Dequantize a single GGUF tensor manually

```python
from aircela import GGUFReader, Dequantizer

reader = GGUFReader("/path/to/model.gguf")
raw = reader.load_tensor_data("blk.0.attn_q.weight")
info = reader.tensors["blk.0.attn_q.weight"]
tensor = Dequantizer.dequantize(raw, shape=info["shape"], qtype=info["qtype"])
print(tensor.shape, tensor.dtype)  # e.g. torch.Size([4096, 4096]) torch.float16
```

---

## ❓ FAQ

**Q: What is the minimum VRAM required?**
As little as **4 GB VRAM** — AirCELA loads only one transformer layer at a time. A 7B model's largest layer is typically ~200 MB.

**Q: Can I run AirCELA on CPU only (no GPU)?**
Yes. `DeviceManager` automatically falls back to CPU if no CUDA GPU is detected. CPU inference is much slower but works on any machine.

**Q: Does AirCELA support Apple Silicon (M1/M2/M3)?**
PyTorch's MPS backend is not explicitly enabled yet. You can run in CPU mode on macOS. MPS support is planned.

**Q: What model architectures are supported?**
Any model using the standard LLaMA/Mistral transformer block: LLaMA 1/2/3, Mistral, TinyLlama, Qwen (partially), and any GGUF from Ollama using these architectures. Phi, Gemma, and GPT-NeoX are planned.

**Q: How does AirCELA differ from llama.cpp?**
llama.cpp is a C++ engine optimized for CPU and Metal. AirCELA is a pure-Python engine optimized for **NVIDIA CUDA GPUs** with layer streaming — it delivers GPU-accelerated inference even when the full model doesn't fit in VRAM.

**Q: How do I report a bug or request a feature?**
Open a [GitHub Issue](https://github.com/gauravbatule/AirCELA/issues) using the provided templates.

**Q: Is commercial use allowed?**
No. The CELA Proprietary License allows personal and educational use only. For commercial licensing, contact gauravbatule@gmail.com.

---

## 📁 Project Structure

```
AirCELA/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md       # Bug report template
│   │   └── feature_request.md  # Feature request template
│   └── PULL_REQUEST_TEMPLATE.md
├── aircela/                    # Main package
│   ├── __init__.py             # Lazy imports (fast startup)
│   ├── engine.py               # Core inference engine
│   ├── transformer.py          # Transformer layer (RoPE, GQA, Flash Attention)
│   ├── prefetch.py             # Double-buffer layer prefetcher
│   ├── gguf.py                 # Fast GGUF parser (mmap-based)
│   ├── quantize.py             # Dequantization kernels (Q4_0, Q6_K, etc.)
│   ├── huggingface.py          # HuggingFace model loader
│   ├── device.py               # Hardware auto-detection
│   └── cli.py                  # Command-line interface
├── examples/
│   ├── basic_generation.py     # HuggingFace model example
│   └── ollama_inference.py     # Ollama/GGUF model example
├── _legacy/                    # Old prototypes (not part of the package)
├── CONTRIBUTING.md             # How to contribute
├── CODE_OF_CONDUCT.md          # Community standards
├── SECURITY.md                 # Security policy
├── CHANGELOG.md                # Version history
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Package configuration
├── LICENSE                     # CELA Proprietary License
└── README.md                   # This file
```

---

## 🔧 Troubleshooting

### "Import takes forever" / Python hangs on startup

**Cause:** PyTorch's first import can take 1–3 minutes on Windows due to CUDA detection and DLL loading.

**Fix:** This is a one-time cost per Python process. AirCELA uses lazy imports so the `aircela` package itself loads instantly — torch only loads when you actually call `CELAEngine`.

**Speed it up:**
1. Add your Python installation folder to Windows Defender exclusions
2. Use an SSD for your Python environment
3. Keep a Python REPL open to avoid repeated cold starts

### "No tokenizer loaded" error

**Cause:** GGUF models from Ollama don't include tokenizers.

**Fix:** Provide a HuggingFace tokenizer ID:
```python
engine = CELAEngine.from_gguf("model.gguf", tokenizer_id="mistralai/Mistral-7B-v0.1")
```

Or use `input_ids` directly:
```python
import torch
ids = torch.tensor([[1, 4071]])
for tok in engine.generate(input_ids=ids, max_tokens=20):
    print(tok)
```

### "MemoryError" during generation

**Cause:** Large models (22B+) require significant RAM for dequantization.

**Fix:**
1. Close other applications to free RAM
2. Use a smaller model (7B or 3B)
3. Make sure you have at least 16GB RAM for 22B models

### "Unsupported GGUF qtype" warning

**Cause:** The model uses a quantization format AirCELA doesn't support yet.

**Supported:** F32, F16, Q4_0, Q4_1, Q8_0, Q6_K

---

## 🤝 Contributing

We welcome contributions! See our community docs:

- 📋 [**Contributing Guide**](CONTRIBUTING.md) — How to set up, code style, PR process
- 🌟 [**Code of Conduct**](CODE_OF_CONDUCT.md) — Community standards
- 🔒 [**Security Policy**](SECURITY.md) — Reporting vulnerabilities
- 📝 [**Changelog**](CHANGELOG.md) — Version history and roadmap

---

## 👨‍💻 Credits

<table>
  <tr>
    <td><strong>Gaurav Batule</strong></td>
    <td>Creator & Lead Developer</td>
  </tr>
  <tr>
    <td colspan="2">
      <em>AirCELA was built by Gaurav Batule to solve the problem of running
      large language models on consumer hardware. The engine's core architecture —
      layer streaming with double-buffer prefetching, native GGUF support, and
      automatic hardware optimization — was designed, developed, and validated
      by Gaurav.</em>
    </td>
  </tr>
  <tr>
    <td colspan="2">
      <a href="https://www.linkedin.com/in/gaurav-batule/">🔗 LinkedIn</a> •
      <a href="https://github.com/gauravbatule/AirCELA">🐙 GitHub</a> •
      <a href="https://buymeacoffee.com/gauravbatule">☕ Buy Me a Coffee</a>
    </td>
  </tr>
</table>

> 🤖 **Vibe Code Notice**: Portions of this codebase were developed with AI assistance.
> All architecture decisions, core algorithms, testing, and validation were performed
> by **Gaurav Batule**.

---

## 📄 License

**CELA Proprietary License** — See [LICENSE](LICENSE)

- ✅ Free for personal and educational use
- ✅ Attribution required (credit Gaurav Batule)
- ❌ Commercial use requires a separate license

**Contact:** gauravbatule@gmail.com

---

<p align="center">
  <strong>Built with ❤️ by Gaurav Batule</strong><br>
  <em>Making large LLMs accessible on consumer hardware</em><br><br>
  <a href="https://www.linkedin.com/in/gaurav-batule/">LinkedIn</a> •
  <a href="https://github.com/gauravbatule/AirCELA">GitHub</a> •
  <a href="https://buymeacoffee.com/gauravbatule">☕ Support</a><br>
  <sub>If AirCELA helped you, consider buying me a coffee!</sub>
</p>
