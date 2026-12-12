---
license: cc-by-4.0
pretty_name: Open LLM VRAM requirements and model API prices
language:
- en
tags:
- llm
- gpu
- vram
- inference
- fine-tuning
- quantization
- pricing
size_categories:
- n<1K
configs:
- config_name: vram_requirements
  data_files: data/vram-requirements.csv
- config_name: model_api_prices
  data_files: data/model-api-prices.csv
---

# Open LLM VRAM requirements and model API prices

Two small, regularly refreshed datasets from [CloudGPU](https://cloudgpu.app/datasets):

| File | Rows | What it is |
|---|---|---|
| `data/vram-requirements.csv` / `.json` | 100 | GPU memory needed to run and fine-tune open-weight models |
| `data/model-api-prices.csv` / `.json` | ~50 | Prices for chat, image, speech, transcription and video models on one OpenAI-compatible API |

A GitHub Action refreshes the files daily from `https://cloudgpu.app/data/`.

## VRAM requirements

For each model: parameters, MoE experts, max context, KV-cache bytes per token,
weights at FP16 / FP8 / Q6_K / 4-bit, total memory at 8K context, the smallest GPU
that fits at FP16 and 4-bit, and memory for QLoRA, LoRA and full fine-tuning.

**Method**

- weights = parameters × bits / 8 (FP16 16, FP8 8, Q6_K 6.56, Q4_K_M 4.85 bits)
- KV cache = per-token KV bytes from the model config × context × sequences
- runtime overhead = 1 GB + 5% of weights; `total_*_8k` is one sequence at 8,192 tokens
- QLoRA = 4.5-bit base × 1.3 + 2 GB; LoRA = 16-bit base × 1.2 + 2 GB; full fine-tune = 18 bytes per parameter (AdamW, mixed precision); training at 2,048 tokens
- Model structure comes from each model's Hugging Face `config.json` and safetensors metadata. The JSON file has the exact method text and the date the configs were read.

These are estimates. Real usage changes with the inference engine, batch size and kernels.
Try other settings in the [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator).

## Model API prices

Prices in USD on [cloudgpu.app](https://cloudgpu.app/models): per 1M input / output /
cached-input tokens for chat models, per image, per 1M characters (text to speech),
per audio second (transcription) and per video. Context length and feature flags are
included where known. The data is generated from the live billing table, so a refresh
can change it. Check [cloudgpu.app/models](https://cloudgpu.app/models) for current prices.

## Load it

```python
from datasets import load_dataset
vram = load_dataset("csv", data_files="https://cloudgpu.app/data/vram-requirements.csv", split="train")
```

```python
import pandas as pd
vram = pd.read_csv("https://cloudgpu.app/data/vram-requirements.csv")
```

## License and citation

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit CloudGPU and link to https://cloudgpu.app/datasets.

```bibtex
@misc{cloudgpu_datasets,
  author       = {{CloudGPU}},
  title        = {Open model GPU VRAM requirements and model API prices},
  year         = {2026},
  howpublished = {\url{https://cloudgpu.app/datasets}},
  note         = {License: CC BY 4.0}
}
```
