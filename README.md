# tiny-lm

A small GPT-style language model built from scratch in PyTorch, written so I'd understand how LLMs work, from the
tokenizer up to LoRA and quantization.

The model is a ~28M parameter decoder-only transformer (8 layers, 8 heads, 512-dim embeddings, 512-token context,
4096-token BPE vocabulary). It's trained on [TinyStories](https://huggingface.co/datasets/noanabeshima/TinyStoriesV2)
and instruction-tuned on [TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct),
on a single Mac (MPS).

## How this was built

The point of this repo was to learn, not to build a polished library. I split the work by asking one question:
would writing this code teach me something?

- **If it would, I wrote it myself**, usually first as a stripped-down version in a notebook: the BPE merge loop,
  attention, the training loop, sampling, the KV cache, `LoRALinear` and its merge, int8 quantization of a single
  tensor and then a `QuantLinear` layer. I also checked each one against something I could trust. The fused attention
  has to match the naive one in outputs and gradients, cached generation has to match the uncached forward pass, LoRA
  has to equal the base model before training, and the quantization error has to stay within `scale / 2`.
- **If it wouldn't, a coding agent (Claude Code) wrote it**: refactoring notebook code into reusable modules in
  `src/`, configuration, checkpoint save/load, plumbing, and much of the code that runs the larger experiments and
  comparisons. I didn't see the value in spending hours on work an agent can do in minutes when it wouldn't teach me
  anything.

The agent also reviewed my implementations. When it found a bug, I usually had it explain the cause rather than
fix it, so I could fix it myself.

The result is that the notebooks hold my own implementations and experiments, and `src/` is mostly the cleaned-up
version. The git history often shows the same pattern: a feature commit, then a "refactor" commit.

## What's in it

Roughly in the order I worked through it:

| Topic | Notebook | Code |
|---|---|---|
| Byte-level BPE tokenizer with special tokens | [tokenizer.ipynb](notebooks/tokenizer.ipynb) | [tokenizer.py](src/tokenizer/tokenizer.py) |
| Data loading from memory-mapped token files | [data.ipynb](notebooks/data.ipynb) | [data.py](src/training/data.py) |
| Transformer, training loop, warmup + cosine LR, Chinchilla-style token budget | [training.ipynb](notebooks/training.ipynb) | [model.py](src/training/model.py), [train.py](src/training/train.py), [optim.py](src/training/optim.py) |
| Sampling: temperature, top-k, top-p | [training.ipynb](notebooks/training.ipynb) | [generate.py](src/training/generate.py) |
| Learned vs rotary positional embeddings | [training.ipynb](notebooks/training.ipynb) | [model.py](src/training/model.py) |
| Fused multi-head attention (one QKV matmul), checked against the per-head version | [mha_fused.ipynb](notebooks/mha_fused.ipynb) | [model.py](src/training/model.py) |
| KV cache for generation | [kv_cache.ipynb](notebooks/kv_cache.ipynb) | [cache.py](src/training/cache.py) |
| Instruction fine-tuning (prompt/story format, loss masking) | [finetuning_data.ipynb](notebooks/finetuning_data.ipynb), [finetuning.ipynb](notebooks/finetuning.ipynb) | [data.py](src/training/data.py) |
| Scoring how well stories follow the prompt (required words) | [scoring.ipynb](notebooks/scoring.ipynb) | |
| LoRA: adapters, Q+V injection, training, merging, adapter-only checkpoints | [lora.ipynb](notebooks/lora.ipynb), [lora_training.ipynb](notebooks/lora_training.ipynb) | [lora.py](src/training/lora.py) |
| Weight quantization: per-tensor / per-channel / group-wise, 3-8 bits | [quantization.ipynb](notebooks/quantization.ipynb) | [quantization.py](src/training/quantization.py) |

## Some findings

Validation loss on the instruction data (200 batches unless noted):

- **Full fine-tune vs LoRA.** The base model scores 1.485. A full fine-tune (15k steps) reaches 0.998. Rank-8 LoRA
  on Q and V (131K trainable parameters, 0.47% of the model) reaches 1.108, so it gets 78% of the improvement.
  It uses far less memory (~0.2 GB vs ~6.3 GB on MPS) but levels off early: most of its gain comes in the first
  1.5k steps. Its stories follow the format but often miss requested features, which the full fine-tune handles.
- **Merged LoRA** weights give the same loss as the unmerged adapters, and the adapter-only checkpoint is 0.5 MB
  instead of 114 MB.
- **int8 weight quantization** shrinks the model from 113 MiB to 41 MiB with no measurable loss change
  (1.4854 → 1.4855).
- **Lower bit widths** (50 batches, fp32 = 1.546): at 4 bits, per-tensor scales fall apart (2.53), per-channel
  holds up (1.61), and groups of 32 do better still (1.56). The first block and the FFN up-projection are the most
  sensitive to quantization.

## Layout

```
notebooks/   my implementations, experiments and results, one notebook per topic
src/
  tokenizer/ BPE tokenizer
  training/  model, training loop, data, generation, KV cache, LoRA, quantization
data/        datasets, tokenizer, checkpoints (not in git)
```

## Running

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run jupyter lab
```

Start with `notebooks/tokenizer.ipynb`, which downloads TinyStories, trains the tokenizer and writes the encoded
data to `data/`. Then `notebooks/training.ipynb` trains the base model. Model and training settings are in
[config.py](src/training/config.py).
