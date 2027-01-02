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
- config_name: vram_context_2_48_0
  data_files: vram-context-2.48.0.csv
- config_name: vram_context_2_50_0
  data_files: vram-context-2.50.0.csv
- config_name: vram_context_2_51_0
  data_files: vram-context-2.51.0.csv
- config_name: vram_context_2_52_0
  data_files: vram-context-2.52.0.csv
- config_name: vram_context_2_53_0
  data_files: vram-context-2.53.0.csv
- config_name: vram_context_2_54_0
  data_files: vram-context-2.54.0.csv
- config_name: vram_context_2_55_0
  data_files: vram-context-2.55.0.csv
- config_name: vram_context_2_71_0
  data_files: vram-context-2.71.0.csv
- config_name: vram_context_2_62_0
  data_files: vram-context-2.62.0.csv
- config_name: vram_context_2_61_0
  data_files: vram-context-2.61.0.csv
- config_name: vram_context_2_60_0
  data_files: vram-context-2.60.0.csv
- config_name: vram_context_2_59_0
  data_files: vram-context-2.59.0.csv
- config_name: vram_context_2_58_0
  data_files: vram-context-2.58.0.csv
- config_name: vram_context_2_57_0
  data_files: vram-context-2.57.0.csv
- config_name: vram_context_2_56_0
  data_files: vram-context-2.56.0.csv
---

# Open LLM VRAM requirements and model API prices

Two small, regularly refreshed datasets from [CloudGPU](https://cloudgpu.app/datasets):

| File | Rows | What it is |
|---|---|---|
| `data/vram-requirements.csv` / `.json` | 100 | GPU memory needed to run and fine-tune open-weight models |
| `data/model-api-prices.csv` / `.json` | ~50 | Prices for chat, image, speech, transcription and video models on one OpenAI-compatible API |

A GitHub Action refreshes the two tables under `data/` daily from `https://cloudgpu.app/data/`.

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

## CloudGPU LLM VRAM Requirements

### How much compressed KV cache does Kimi K2 Instruct need at 128K?

For one sequence of 131,072 tokens, the estimated cache is **8.58 GiB** if the runtime stores one compressed latent and one rotary key per layer in 16-bit precision. The [model configuration](https://huggingface.co/moonshotai/Kimi-K2-Instruct/raw/main/config.json) gives 61 layers × (512 latent + 64 rotary elements) × 2 bytes = 70,272 bytes per token. The [nine estimates](./vram-context-2.71.0.csv) use 0.54 GiB at 8,192 tokens, 2.14 GiB at 32,768 and 8.58 GiB at 131,072 across all three weight precisions. An engine that expands keys and values needs a separate memory calculation.

### Can Hermes 3 70B generate 2,048 tokens after a 30,720-token prompt on 48 GiB?

The estimate exceeds the budget by **0.06 calculator units**. One sequence with 4-bit weights and a 16-bit KV cache reaches 32,768 tokens including output. The [32K row](./vram-context-2.71.0.csv) totals **48.06**: 35.3 for weights + 2.76 for overhead + 10 for cache.

For a shorter request, 24,576 input tokens plus 4,096 output tokens use 28,672 positions. At 320 KiB per token, the cache takes 8.75 GiB, bringing the [estimate](https://cloudgpu.app/vram/hermes-3-llama-3-1-70b) to **46.81** with 1.19 left in calculator units. Include template tokens in the prompt. Runtime allocations can consume that margin, so test with the intended inference engine.

### How much context can Devstral Small 24B on a 24 GiB card afford?

For one sequence with 4-bit weights and a 16-bit KV cache, **32K fits the estimate and 128K exceeds it**. The [v2.71.0 CSV](./vram-context-2.71.0.csv) assigns 12 calculator units to weights and 1.6 to overhead. A budget of 24 leaves 10.4 for cache. At 5 GiB per 32,768 tokens, that gives a theoretical ceiling of about **68,157 tokens** including generated output. Use the [calculator](https://cloudgpu.app/vram/devstral-small-24b) with your actual precision and leave room for runtime allocations.

| Total tokens | KV cache (GiB) | Estimated total (calculator units) | Margin against 24 |
| ---: | ---: | ---: | ---: |
| 8,192 | 1.25 | 14.85 | +9.15 |
| 32,768 | 5 | 18.6 | +5.4 |
| 131,072 | 20 | 33.6 | −9.6 |

The 68,157-token figure is interpolated from the cache rate. It has no safety margin and has not been benchmarked.

### GLM-4-32B-0414 output budget: can a 30,000-token prompt generate 4,096 tokens?

No. With [32,768 configured positions](https://huggingface.co/zai-org/GLM-4-32B-0414/raw/main/config.json), a fully formatted 30,000-token prompt leaves **2,768 tokens** for generation. To generate 4,096 tokens, trim 1,328 input tokens. Count chat templates and tool definitions in the input.

| Reserved output tokens | Maximum formatted input tokens |
| ---: | ---: |
| 2,048 | 30,720 |
| 4,096 | 28,672 |
| 8,192 | 24,576 |

All three splits use the same total window. For one sequence at that limit, the [4-bit estimate](https://cloudgpu.app/vram/glm-4-32b) is **19.71** in calculator units (16 weights + 1.91 KV cache + 1.8 overhead). In the [CSV](./vram-context-2.71.0.csv), filter by slug `glm-4-32b`, 4 bits and 32,768 tokens. The 131,072-token estimate exceeds the configured window.

### Does NeMo 12B fit on a 24 GiB GPU at 32K and 128K?

For one sequence with 4-bit weights and a 16-bit KV cache, [NeMo 12B](https://cloudgpu.app/vram/mistral-nemo-12b) fits at **32,768 tokens (12.4)** and exceeds the budget at **131,072 tokens (27.41)** in calculator units. The [v2.71.0 rows](./vram-context-2.71.0.csv) leave 11.6 units free at 32K and fall short by 3.41 at 128K. The cache quadruples from 5 to 20 GiB while weights and overhead stay fixed. Totals use unrounded inputs. Count prompt and generated tokens together and allow space for runtime allocations.

### Why does the memory gap between R1 Distill 7B and 8B grow at 128K?

At 131,072 tokens, [Llama 8B](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b) needs an estimated **21.2 GB** versus **11.99 GB** for [Qwen 7B](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b). Of the 9.21 GB difference in calculator units, 9 comes from the KV cache (16 versus 7 GiB), 0.2 from weights and 0.01 from overhead. At 8,192 tokens the gap is just 6.20 − 5.43 = 0.77 GB. Compare one sequence with 4-bit weights and 16-bit cache in the [v2.71.0 CSV](./vram-context-2.71.0.csv). Both windows pass the configuration check. Runtime allocations can still limit usable context.

### How do I cite a VRAM estimate after the daily refresh?

We are the CloudGPU team. Cite the snapshot version, model slug, precision, context length and concurrency. The following example pins v2.53.0 to the revision containing all five snapshot configurations. [Fixed dataset card](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/blob/20709fe3f502b8a913dd7be7a380f6a3ddc97a40/README.md) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

```python
from datasets import load_dataset

snapshot = load_dataset(
    "CloudGPUap/open-llm-vram-and-api-prices",
    name="vram_context_2_53_0",
    revision="20709fe3f502b8a913dd7be7a380f6a3ddc97a40",
    split="train",
)
assert len(snapshot) == 900
```

For Qwen2.5-7B-Instruct with one 32,768-token sequence, 8-bit weights and a 16-bit cache, cite **10.73 GB** as the estimated VRAM requirement. Include the configuration status when quoting longer contexts. [Reproduction guide](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/blob/bd9787a128b9b8b2d48571f6fe38e3deb1104ad6/VRAM-2.53.0.md) · [Model estimates](https://cloudgpu.app/vram/qwen2-5-7b)

### Does 8.02 GB of free VRAM mean Qwen2.5-Coder-7B-Instruct can handle 128K?

The default configuration supports 32,768 tokens. At 131,072 tokens, the single-sequence estimate with 8-bit weights and a 16-bit KV cache is 15.98 GB. That leaves an estimated 8.02 GB on a 24 GB card, while the request exceeds the configured window by 98,304 tokens. The CloudGPU team checked these values against the v2.54.0 snapshot. [Model configuration](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/raw/main/config.json) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

Download the [fixed v2.54.0 CSV](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/9befa80cf1f21f5684a86955c4848302c64b4424/vram-context-2.54.0.csv) and run this Python example in the download directory. It verifies the file digest before selecting the three scenarios.

```python
import csv
import hashlib
from pathlib import Path

path = Path("vram-context-2.54.0.csv")
assert hashlib.sha256(path.read_bytes()).hexdigest() == "05f581fa64bdd40c8749021cd0fd9925d3eb5ef42c53210e7e54c44f8f0755b0"
with path.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))

for row in rows:
    if (row["slug"] == "qwen2-5-coder-7b"
            and float(row["bits_per_param"]) == 8
            and int(row["concurrency"]) == 1):
        print(row["context_length"], row["total_vram_gb"], row["context_status"])
```

| Tokens | Estimated VRAM | Context status |
| ---: | ---: | --- |
| 8,192 | 9.42 GB | within_config_limit |
| 32,768 | 10.73 GB | within_config_limit |
| 131,072 | 15.98 GB | above_config_limit |

### Can Mistral Small 3.1 24B generate another 4,096 tokens after a 131,072-token prompt?

The [configured window](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/raw/main/config.json) fits 126,976 prompt tokens plus 4,096 generated tokens. Include formatting and image tokens in that prompt budget. A full 131,072-token prompt uses every position. At full length the single-sequence estimate with 4-bit weights is **33.6 GB** (12 GB weights + 20 GiB cache + 1.6 GB overhead in calculator units). [Model page](https://cloudgpu.app/vram/mistral-small-3-1-24b)

### Can Phi-4 take a 32,768-token prompt?

[Phi-4](https://huggingface.co/microsoft/phi-4/raw/main/config.json) has 16,384 configured positions. A 32,768-token prompt exceeds that limit by 16,384 tokens. For 2,048 output tokens, allow up to 14,336 input tokens including formatting. [Check memory use](https://cloudgpu.app/vram/phi-4-14b)

Choose `vram_context_2_60_0` for 201 rows within configured windows, 72 above and 630 awaiting review. [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/88f527a7d796e8f4184de66eb6046e04db62b245)

### How much KV cache does R1 Distill Llama 70B need for four 8K sequences?

Four independent 8,192-token sequences need **10 GiB** of 16-bit KV cache in total. Each sequence uses 80 layers × 8 KV heads × 128 elements × 2 tensors × 2 bytes × 8,192 tokens, or 2.5 GiB. The weights are shared across sequences. The [model configuration](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/raw/main/config.json) sets a 131,072-token limit per sequence. [Calculate VRAM for this model](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b)

Select `vram_context_2_59_0` for 189 scenarios within configured limits, 63 above and 648 awaiting verification. [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/895e4b31d4b5f7479d4b8014dc5d8cfc3bb5f4d8)

### How much extra KV cache does GLM-4.5 need to grow from 32K to 128K?

Allow **34.5 GiB extra** for a single sequence with a 16-bit cache. The [model configuration](https://huggingface.co/zai-org/GLM-4.5/raw/main/config.json) gives 92 layers, 8 KV heads and 128 elements per head. The additional 98,304 positions use 98,304 × 92 × 8 × 128 × 2 tensors × 2 bytes, taking the cache from 11.5 to 46 GiB. [GLM-4.5 memory estimates](https://cloudgpu.app/vram/glm-4-5)

### How much KV cache does R1 Distill Qwen 14B use at 32K?

At 32,768 tokens one sequence uses **6 GiB** of 16-bit KV cache. The [configuration](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B/raw/main/config.json) gives 48 layers × 8 KV heads × 128 elements × 2 tensors × 2 bytes per token. That works out to 192 KiB per token. [Model estimates](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b)

### What happens to R1 Distill Qwen 7B cache when context grows from 8K to 32K?

The 16-bit KV cache grows from **0.44 GiB to 1.75 GiB** per sequence. With 28 layers, four KV heads and 128 elements per head, each token takes 28 × 4 × 128 × 2 tensors × 2 bytes = 56 KiB. Adding 24,576 tokens costs 1.3125 GiB before rounding. [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/config.json) · [VRAM estimates](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b)

Choose `vram_context_2_71_0` for 297 rows within configured limits, 72 above and 531 awaiting review. [Source](https://github.com/cloudgpu-app/cloudgpu-examples/commit/e5c725a4352a7246cdca5e3d719fbdd48ac669dc)

Use `vram_context_2_62_0` for 219 rows within configured limits, 72 above and 612 awaiting review. [Source](https://github.com/cloudgpu-app/cloudgpu-examples/commit/8d217a4c95b579ac5111aef5f91951b1595c1ea6)

Select `vram_context_2_61_0` for 210 cases within configured limits, 72 above and 621 awaiting review. [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/0cd0c750648d29c3cde733e600aceed74a6af6ee)

### Which verified 4-bit model fits a 16 GB estimate at 131,072 tokens?

R1 Distill Qwen 7B is the only match among the 41 models checked in v2.71.0. The calculator estimates **11.99 GB** for one sequence by adding 3.8 GB of weights, 7 GiB of KV cache and 1.19 GB of overhead in calculator units. The [configured window](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/config.json) includes both prompt and output. [Download the CSV](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/main/vram-context-2.71.0.csv) and run the following query in DuckDB.

```sql
SELECT slug, weights_gb, kv_cache_gb, overhead_gb, total_vram_gb
FROM 'vram-context-2.71.0.csv'
WHERE context_length = 131072 AND bits_per_param = 4
  AND context_status = 'within_config_limit'
  AND total_vram_gb <= 16
```

### Will R1 Distill Qwen 14B fit on a 16 GB GPU at 32K with 4-bit weights?

The single-sequence estimate is **14.77 GB**, leaving 1.23 GB of estimated headroom. The calculator adds 7.4 GB for weights, 6 GiB for 16-bit KV cache and 1.37 GB for overhead in calculator units. At 131,072 tokens, the cache grows to 24 GiB and the total reaches 32.77 GB. [Download the v2.62.0 Parquet file](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/refs%2Fconvert%2Fparquet/vram_context_2_62_0/train/0000.parquet) to reproduce all three estimates in DuckDB.

```sql
SELECT context_length, kv_cache_gb, total_vram_gb
FROM '0000.parquet'
WHERE slug = 'deepseek-r1-distill-qwen-14b' AND bits_per_param = 4
ORDER BY context_length
```

### How much KV cache does GLM-4.5 need at 128K with 4-bit weights?

One sequence at 131,072 tokens uses **46 GiB** of 16-bit KV cache. That is 92 layers × 8 KV heads × 128 elements × 2 tensors × 2 bytes × 131,072 tokens. The same sequence uses 40 GiB on R1 Distill Llama 70B and 32 GiB on R1 Distill Qwen 32B. [Download v2.61.0](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/refs%2Fconvert%2Fparquet/vram_context_2_61_0/train/0000.parquet) and run this DuckDB query to reproduce the three largest cache estimates among models within their configured windows.

```sql
SELECT slug, kv_cache_gb
FROM '0000.parquet'
WHERE context_length = 131072 AND bits_per_param = 4
  AND context_status = 'within_config_limit'
ORDER BY kv_cache_gb DESC, slug
LIMIT 3
```

### How much KV cache do four independent 128K sequences require?

With 16-bit KV entries and four fully occupied sequences of 131,072 tokens each, GLM-4.5 needs **184 GiB** of cache (4 × 46 GiB). R1 Distill Llama 70B needs 160 GiB and R1 Distill Qwen 32B needs 128 GiB. These estimates assume each sequence stores its own cache. Add one copy of the weights for a single shared model instance. [Estimate total VRAM](https://cloudgpu.app/gpu-vram-calculator)

### Which checked model exceeds its window at 32,768 tokens with 4-bit weights?

Phi-4 is the only one in v2.60.0. Its estimated 14.97 GB includes 7.35 GB of weights, 6.25 GiB of KV cache and 1.37 GB of overhead in calculator units. Its configured window covers 16,384 tokens. [Download the Parquet file](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/refs%2Fconvert%2Fparquet/vram_context_2_60_0/train/0000.parquet) and run this DuckDB query to reproduce the result.

```sql
SELECT slug, total_vram_gb, context_status
FROM '0000.parquet'
WHERE bits_per_param = 4 AND context_length = 32768
  AND context_status = 'above_config_limit'
```

### How many models still fit when the sequence grows from 32K to 128K?

In v2.71.0, **18 of 41 checked models** support 131,072 positions. At 32,768 tokens, 40 of the 41 checked models fit. At 128K, 18 models × 3 weight precisions give 54 qualifying rows. Count distinct model slugs when comparing coverage across precisions. [CloudGPU calculator](https://cloudgpu.app/gpu-vram-calculator)

| Tokens per sequence | Within configured limit | Above configured limit | Awaiting review |
| --- | ---: | ---: | ---: |
| 8,192 | 41 | 0 | 59 |
| 32,768 | 40 | 1 | 59 |
| 131,072 | 18 | 23 | 59 |

[Download the CSV](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/main/vram-context-2.71.0.csv) and run this DuckDB query to list the eighteen models.

```sql
SELECT DISTINCT slug, config_url
FROM 'vram-context-2.71.0.csv'
WHERE context_length = 131072 AND context_status = 'within_config_limit'
ORDER BY slug
```

Choose `vram_context_2_58_0` for 171 rows within configured windows, 63 above and 666 awaiting review. [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/8640dc4f98c9f79eec8ede3f85a71a72696ecdd5)

### How many tokens fit after a 128K prompt on R1 and V3.1?

Both [R1](https://huggingface.co/deepseek-ai/DeepSeek-R1/raw/main/config.json) and [V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1/raw/main/config.json) allow 163,840 configured positions. With formatting included, 163,840 − 131,072 leaves 32,768 positions for generation. At that prompt length, compressed 16-bit MLA cache takes 8.58 GiB per sequence (61 × 576 × 2 × 131,072 bytes). Check the runtime cap before reserving output. [R1 calculator details](https://cloudgpu.app/vram/deepseek-r1)

### How can I check the context limit before filtering by VRAM?

For a single 131,072-token sequence, filter by `context_status` first. This snapshot has 300 such rows across 100 models and three precisions. Of these, 4 models fit their configured window, 21 exceed it and 75 await review. Count distinct slugs to avoid counting each precision as a separate model.

[Download Parquet](https://huggingface.co/api/datasets/CloudGPUap/open-llm-vram-and-api-prices/parquet/vram_context_2_57_0/train/0.parquet) and run this query in DuckDB with the file saved as `0.parquet`.

```sql
SELECT context_status, count(DISTINCT slug) AS models, count(*) AS scenarios
FROM '0.parquet'
WHERE context_length = 131072 AND concurrency = 1
GROUP BY context_status
ORDER BY context_status
```

Select `vram_context_2_57_0` for 162 scenarios within configured limits, 63 above and 675 awaiting review. [Source](https://github.com/cloudgpu-app/cloudgpu-examples/commit/2684c117192c045a8838df4dcc7ae2cef492c787)

### How much VRAM does Qwen3-Coder-30B-A3B-Instruct need at 128K?

We are the CloudGPU team. For a single 131,072-token sequence with 8-bit weights and a 16-bit KV cache, the calculator estimates **45.02 GB**. At 32,768 tokens it estimates **36.02 GB**. The extra 98,304 tokens add **9 GiB** of KV cache across 48 layers with four KV heads and 128 values per head. The estimate assumes all experts reside on the GPU. [Model estimates](https://cloudgpu.app/vram/qwen3-coder-30b-a3b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

The 30B-A3B and 480B-A35B Instruct configurations specify **262,144 positions**. With 131,072 input tokens including formatting, the context window has 131,072 positions left. The runtime and available memory can further limit generation. [30B-A3B configuration](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/raw/main/config.json) · [480B-A35B configuration](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct/raw/main/config.json)

Select `vram_context_2_56_0` to reproduce the 2027-01-01 snapshot. Across 900 scenarios, **144 fit verified windows**, **63 exceed them** and **693 await review**. Each of the two newly checked models contributes nine scenarios within its configured window. [Fixed CSV](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/4d509b2aeaf94e6c8f5a084c4ae9fed29465377a/vram-context-2.56.0.csv) · [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/4b8e817d040e09036fa781e6b13f00c1b2f1a220)

### How many text tokens fit alongside images in Qwen2.5-VL-7B-Instruct?

We are the CloudGPU team. The default window holds **128,000 tokens**. If the processor counts 8,192 visual tokens and you reserve 4,096 tokens for the response, **115,712 tokens** remain for text, instructions and formatting. Check the complete input length after processing the images. The 131,072-token estimate exceeds the configured window by 3,072 tokens. [Configuration](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/raw/main/config.json) · [Model estimates](https://cloudgpu.app/vram/qwen2-5-vl-7b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

At 32,768 total tokens with one sequence, 8-bit weights and a 16-bit KV cache, the estimate is **11.46 GB**. Vision processing can add temporary memory use. The v2.55.0 snapshot includes 900 scenarios, of which 126 fit checked limits, 63 exceed them and 711 await verification. [Fixed CSV](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/70e02e67aaa98dab6a8c009a4bb2667f621756b5/vram-context-2.55.0.csv) · [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/4d11aac7e0012d0dbbf12b504a22418c937f64c9)

```python
import csv
import hashlib
from pathlib import Path

path = Path("vram-context-2.55.0.csv")
assert hashlib.sha256(path.read_bytes()).hexdigest() == "f7012cf0b783a57243843b6f2f34880cc8bc8c2956f56934fc148c48fcb53c73"
with path.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 900 and len(rows[0]) == 22
print(sum(row["context_status"] == "within_config_limit" for row in rows))
```

### How much VRAM does Qwen2.5-Coder-7B-Instruct need at 8K and 32K?

We are the CloudGPU team. For one sequence with 8-bit weights and a 16-bit KV cache, the estimate rises from **9.42 GB at 8,192 tokens** to **10.73 GB at 32,768 tokens**. The additional 24,576 tokens use 1.3125 GiB of cache (28 layers × 4 KV heads × 128 values × 2 for keys and values × 2 bytes × 24,576 tokens). With 4,096 tokens reserved for output, the 32K window leaves 28,672 tokens for formatted input. [Model configuration](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/raw/main/config.json) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

Select `vram_context_2_54_0` for v2.54.0. Of 900 scenarios, 108 fit verified context windows, 54 exceed them and 738 await review. [CSV](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/00bad28593681761265aff4734e2f64d857a79bd/vram-context-2.54.0.csv) · [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/b5776c122b6cd067d9e9dac54f8fec64cf216f34)

### How much extra KV cache does Qwen2.5-7B-Instruct need from 8K to 32K?

We are the CloudGPU team. For one sequence with FP16 cache, going from 8,192 to 32,768 tokens adds **1.3125 GiB** of cache. Each token uses 28 layers × 4 KV heads × 128 values × 2 for keys and values × 2 bytes = 57,344 bytes. With 8-bit weights, estimated VRAM rises from **9.42 GB to 10.73 GB**. The default window includes both input and output. [Configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

Choose `vram_context_2_53_0` for the 2026-12-31 snapshot. Across 900 rows, 84 fit verified limits, 42 exceed them and 774 await review. [CSV](./vram-context-2.53.0.csv) · [Source](https://github.com/cloudgpu-app/cloudgpu-examples/commit/dda7163baeb81a1f163bda973f83f10f360e903e)

### How many input tokens fit if Qwen2.5-14B-Instruct needs a 4K reply?

We are the CloudGPU team. With the default 32,768-token window, reserve 4,096 tokens for generation and allow **28,672 input tokens** including system instructions, chat formatting and prior messages. At the full 32,768 tokens, one sequence with 8-bit weights and FP16 cache uses an estimated **22.51 GB** (14.77 GB weights + 6.00 GiB cache + 1.74 GB overhead under the calculator convention). [Model configuration](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/config.json) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator) · [Model details](https://cloudgpu.app/vram/qwen2-5-14b)

Select `vram_context_2_52_0` for the 2026-12-31 snapshot. Of 900 scenarios, 66 fit the checked limits, 33 exceed them and 801 await verification. [Download CSV](./vram-context-2.52.0.csv) · [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/4a1659948cef7ee32c8e686f6458378261e258bf)

### How much VRAM does Qwen3-32B need at 32K?

We are the CloudGPU team. For one 32,768-token sequence with 16-bit weights and FP16 KV cache, we estimate **77.88 GB**. The weights use 65.60 GB, the cache uses 8 GB and overhead adds 4.28 GB. At 131,072 tokens the estimate rises to 101.88 GB and exceeds the default 40,960-token window. [Configuration](https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json) · [Model estimates](https://cloudgpu.app/vram/qwen3-32b) · [Calculator](https://cloudgpu.app/gpu-vram-calculator)

Load `vram_context_2_51_0` for the 2026-12-31 snapshot. Of 900 scenarios, 48 fit the checked window, 24 exceed it and 828 await verification. For a reproducible comparison, filter by `slug`, `precision` and `context_length`. [CSV](./vram-context-2.51.0.csv) · [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/ca85b175fc1638aa24656c9dd6dace18e2ebf3f0)

### Can Qwen3-14B use 128K with 52.08 GB of VRAM?

The default configuration supports 40,960 tokens. The 52.08 GB estimate models a single 131,072-token sequence with 16-bit weights and FP16 cache, exceeding the configured window by 90,112 tokens. At 32,768 tokens the estimate is 37.08 GB. [Model configuration](https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json) · [Model page](https://cloudgpu.app/vram/qwen3-14b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

The CloudGPU team checked 45 of 900 estimates in v2.50.0. Of those, 30 fit the configured length and 15 exceed it. The remaining 855 await verification. Select `vram_context_2_50_0` in the loading example below to reproduce this release. [CSV](./vram-context-2.50.0.csv) · [Source revision](https://github.com/cloudgpu-app/cloudgpu-examples/commit/7eabbaa7b4e84cb96ffc9ad52e27bb324ff8fda9)

### Archived v2.48.0 snapshot

Choose `vram_context_2_48_0` for a fixed snapshot of 100 models × 3 weight precisions × 3 sequence lengths. The CloudGPU team maintains this table. [CSV download](./vram-context-2.48.0.csv) · [Source and generator](https://github.com/cloudgpu-app/cloudgpu-examples/tree/9e9ce77e44197df516109c6b51bb6ace62ff7991/llm-vram-requirements)

Use `slug`, `precision` and `context_length` together to identify a row. Each estimate covers one sequence. Add `weights_gb`, `kv_cache_gb` and `overhead_gb` before rounding to obtain `total_vram_gb`. The cache uses FP16 across all three weight precisions. GPU suggestions reflect estimated capacity. Check `context_status` before deployment. Of 900 estimates, six fall within the checked model limit, three exceed it and 891 await verification. The source and check date appear in `config_url` and `config_checked_at` for verified rows.

Cite as CloudGPU team, *CloudGPU LLM VRAM Requirements*, v2.48.0, 2026-12-31, CC BY 4.0. Include the model, precision and sequence length when quoting a result.

## Model API prices

Prices in USD on [cloudgpu.app](https://cloudgpu.app/models): per 1M input / output /
cached-input tokens for chat models, per image, per 1M characters (text to speech),
per audio second (transcription) and per video. Context length and feature flags are
included where known. The data is generated from the live billing table, so a refresh
can change it. Check [cloudgpu.app/models](https://cloudgpu.app/models) for current prices.

## How does context length affect Qwen2.5-14B-Instruct at 8 bits?

We are the CloudGPU team. For one sequence with 8-bit weights and FP16 KV cache, increasing context from 8,192 to 32,768 tokens adds **4.50 GB** to the estimated VRAM requirement, from **18.01 GB to 22.51 GB**. The 131,072-token scenario estimates 40.51 GB and exceeds the default 32,768-token limit. [Model page](https://cloudgpu.app/vram/qwen2-5-14b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

Download the [v2.52.0 Parquet file](https://huggingface.co/api/datasets/CloudGPUap/open-llm-vram-and-api-prices/parquet/vram_context_2_52_0/train/0.parquet) as `vram252.parquet` and run this DuckDB query. The CSV and Parquet matched across all 900 rows and 22 columns on 2026-12-31, including null values.

```sql
SELECT context_length, total_vram_gb, context_status
FROM read_parquet('vram252.parquet')
WHERE slug = 'qwen2-5-14b' AND bits_per_param = 8 AND concurrency = 1
ORDER BY context_length
```

## How much more KV cache does a 128K coding session need than a 32K session?

We are the CloudGPU team. For Qwen3-Coder-30B-A3B-Instruct, one sequence with a 16-bit KV cache uses **3 GiB at 32,768 tokens** and **12 GiB at 131,072 tokens**. The extra 98,304 tokens add **9 GiB**. With 8-bit weights, the calculator estimates **36.02 GB** and **45.02 GB** respectively. Both lengths fit the configured 262,144 positions. [Model configuration](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/raw/main/config.json) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

Download the [fixed v2.56.0 CSV](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/resolve/4d509b2aeaf94e6c8f5a084c4ae9fed29465377a/vram-context-2.56.0.csv) and run this DuckDB query in the download directory. The calculator rounds each total after adding the full-precision components.

```sql
SELECT context_length, kv_cache_gb, total_vram_gb, context_status
FROM read_csv_auto('vram-context-2.56.0.csv')
WHERE slug = 'qwen3-coder-30b-a3b'
  AND bits_per_param = 8
  AND concurrency = 1
  AND context_length IN (32768, 131072)
ORDER BY context_length
```

| Tokens | KV cache (GiB) | Estimated VRAM (GB) | Context status |
| ---: | ---: | ---: | --- |
| 32,768 | 3.00 | 36.02 | within_config_limit |
| 131,072 | 12.00 | 45.02 | within_config_limit |

## Query the v2.50.0 snapshot with DuckDB

[Download the Parquet file](https://huggingface.co/api/datasets/CloudGPUap/open-llm-vram-and-api-prices/parquet/vram_context_2_50_0/train/0.parquet) as `vram.parquet`. This query counts distinct models and combinations of model, precision and sequence length.

```sql
SELECT context_status, count(DISTINCT slug) AS models, count(*) AS scenarios
FROM read_parquet('vram.parquet')
GROUP BY context_status
ORDER BY context_status
```

The five checked models each have six scenarios within the configured limit and three above it. The other 95 models account for 855 unchecked scenarios. A model can appear in both checked groups. Count distinct slugs across the full table to get 100 models. On 2026-12-31 the CloudGPU team compared all 900 rows across 22 columns with the CSV, including missing values. [Browse the rows](https://huggingface.co/datasets/CloudGPUap/open-llm-vram-and-api-prices/viewer/vram_context_2_50_0/train) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

## Load the v2.48.0 VRAM snapshot

[Download Parquet](https://huggingface.co/api/datasets/CloudGPUap/open-llm-vram-and-api-prices/parquet/vram_context_2_48_0/train/0.parquet) or select the configuration explicitly with Python. The following query returns 4.81, 5.13 and 5.76 GB for 4-, 8- and 16-bit weights respectively at 32K with a single sequence.

```python
from datasets import load_dataset

table = load_dataset(
    "CloudGPUap/open-llm-vram-and-api-prices",
    name="vram_context_2_48_0",
    split="train",
)
rows = table.filter(lambda r: r["slug"] == "qwen3-0-6b" and r["context_length"] == 32768)
for row in rows.sort("bits_per_param"):
    print(row["bits_per_param"], row["total_vram_gb"])
```

The Parquet file stores token counts as integers, memory estimates as doubles and configuration dates as strings. Use `context_status` to check coverage. The 891 unchecked rows have null configuration dates and URLs. All three multi-node Kimi-K2 rows have null `headroom_gb`. Keep those values missing when computing average headroom.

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
