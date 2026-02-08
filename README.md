# Multi-LoRA Serving with vLLM

> Serve multiple LoRA adapters concurrently on a single base model with automatic hot-swapping and per-request routing.

## Overview

### What is this?

This workflow lets you run a single large language model (the "base model") and dynamically apply different LoRA adapters to individual requests at inference time. Instead of deploying a separate copy of the model for every fine-tuned variant, you deploy once and route each request to the right adapter.

### Why use this?

Fine-tuning with LoRA produces small adapter weight files (typically <1% of the base model). Without multi-LoRA serving, you would need to load a full model copy per adapter — multiplying GPU costs by the number of variants. This workflow eliminates that cost by sharing the base model weights and swapping only the small adapter layers, managed by an LRU cache in vLLM.

### When to use this?

Use this workflow when you have one base model and multiple LoRA adapters that need to serve requests simultaneously.

**Example use cases:**
- **Multi-tenant serving** — different customers each have a fine-tuned adapter (e.g., tone, domain)
- **A/B testing** — compare adapter variants on live traffic with per-request routing
- **Specialized skills** — serve SQL, code-generation, and chat adapters from a shared base model
- **Cost optimization** — consolidate many fine-tuned models onto fewer GPUs

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x (or ROCm-compatible AMD GPU)
- At least 16 GB GPU memory for a 3B-parameter base model
- HuggingFace account (for gated models like Llama)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vllm-project-vllm-multi-lora-serving.git
cd workflow-vllm-project-vllm-multi-lora-serving
pip install -r requirements.txt
```

### Basic Usage

Run the minimal self-contained example:

```bash
python scripts/quick_start.py
```

Or use the full config-driven workflow:

```bash
python scripts/serve.py --config config/default.yaml
```

---

## Project Structure

```
workflow-vllm-project-vllm-multi-lora-serving/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Engine, LoRA, and adapter configuration
├── src/
│   ├── __init__.py
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── lora_engine.py        # Engine initialization, request submission, run loop
│   │   └── output_processor.py   # Parse RequestOutput into structured results
│   ├── lora/
│   │   ├── __init__.py
│   │   └── adapter_manager.py    # Download adapters, create LoRARequest objects
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loading and validation
├── scripts/
│   ├── serve.py                  # Full config-driven entry point
│   └── quick_start.py            # Minimal self-contained example
└── tests/
    └── test_config.py            # Config validation tests
```

**Why this structure?** The workflow has three distinct concerns: engine management, adapter lifecycle, and configuration. Separating them into `src/engine/`, `src/lora/`, and `src/utils/` mirrors how the vLLM codebase itself is organized and makes each component independently testable.

---

## Configuration

All settings live in a single YAML file. See [`config/default.yaml`](config/default.yaml) for the full example.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.name` | HuggingFace model ID or local path for the base model | `meta-llama/Llama-3.2-3B-Instruct` |
| `model.tensor_parallel_size` | Number of GPUs for tensor parallelism | `1` |
| `model.gpu_memory_utilization` | Fraction of GPU memory for KV cache | `0.9` |
| `lora.enable` | Enable multi-LoRA support (must be `true`) | `true` |
| `lora.max_loras` | Max adapters active in a single batch | `4` |
| `lora.max_lora_rank` | Maximum LoRA rank across all adapters | `16` |
| `lora.max_cpu_loras` | CPU-side LRU cache size for adapter hot-swapping | `8` |
| `sampling.temperature` | Sampling temperature (0.0 = greedy) | `0.0` |
| `sampling.max_tokens` | Max tokens to generate per request | `256` |

### Adapter Registry

Register adapters in the `adapters` section of the config:

```yaml
adapters:
  - name: "sql-lora"
    id: 1
    source: "jeeejeee/llama32-3b-text2sql-spider"
  - name: "chat-lora"
    id: 2
    source: "/local/path/to/adapter"
```

Each adapter needs:
- A unique `name` (used to route requests)
- A unique integer `id` (> 0, used internally by vLLM)
- A `source` (HuggingFace repo ID or local directory path)

---

## Detailed Usage

### Step-by-Step Guide

**1. Prepare LoRA Adapters**

Adapters are PEFT checkpoints trained on the same base model architecture. They can be stored on HuggingFace Hub or locally. The `AdapterManager` handles downloading automatically.

**2. Configure the Engine**

Edit `config/default.yaml` to set your base model and LoRA capacity. Key trade-offs:
- Higher `max_loras` = more adapters per batch, but more GPU memory
- Higher `max_cpu_loras` = faster swapping when rotating many adapters
- `max_lora_rank` must be >= the rank of every adapter you plan to use

**3. Create Prompts**

Prompts are a list of dicts with `"text"` and optional `"adapter"` keys:

```yaml
# prompts.yaml
- text: "Explain quantum computing in simple terms"
  # No adapter — uses the base model

- text: "[user] Write a SQL query... [/user] [assistant]"
  adapter: "sql-lora"
```

**4. Run Inference**

```bash
python scripts/serve.py --config config/default.yaml --prompts prompts.yaml
```

**5. Process Results**

The script prints structured output showing which adapter handled each request, the generated text, token count, and finish reason.

### Advanced Options

```bash
# Override sampling temperature
python scripts/serve.py --config config/default.yaml --temperature 0.7

# Override max output tokens
python scripts/serve.py --config config/default.yaml --max-tokens 512

# Use the minimal example with a different model
python scripts/quick_start.py --model meta-llama/Llama-3.2-1B-Instruct

# Use a different LoRA adapter
python scripts/quick_start.py --lora-repo your-org/your-lora-adapter
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all public function signatures.

---

## References

- [vLLM Documentation](https://docs.vllm.ai)
- [vLLM GitHub Repository](https://github.com/vllm-project/vllm)
- [PEFT (Parameter-Efficient Fine-Tuning) Documentation](https://huggingface.co/docs/peft)
- [LoRA: Low-Rank Adaptation of Large Language Models (paper)](https://arxiv.org/abs/2106.09685)

---

## License

Apache-2.0 — see the [vLLM project license](https://github.com/vllm-project/vllm/blob/main/LICENSE) for details.
