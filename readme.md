# GPT-2 from Scratch

A PyTorch implementation of GPT-2 Small and a transfer-learning pipeline for 20-class topic classification, developed for Columbia University's graduate Natural Language Processing course (COMS W4705, Spring 2026).

## Overview

The project implements the core architecture and training loop directly in Python and PyTorch, with pretrained GPT-2 weights available as an optional initialization. It explores how a decoder-only transformer can be adapted from next-token prediction to supervised text classification.

![GPT-2 architecture](gpt-2.png)

## Implementation

- Token and learned positional embeddings, 12 decoder blocks, causal multi-head self-attention, residual connections, layer normalization, and MLP layers.
- Weight-tied language-model head and compatible pretrained GPT-2 weight loading.
- Batched autoregressive generation with temperature, greedy and nucleus sampling, and a key-value cache.
- A sequence-classification head over the final non-padding token's representation.
- A fine-tuning loop for the 20 Newsgroups dataset with AdamW, separate learning rates for the backbone and classification head, warmup and decay, gradient clipping, TensorBoard logging, held-out accuracy evaluation, and checkpoint saving.

## Repository structure

| Path | Purpose |
| --- | --- |
| [src/gpt2.py](src/gpt2.py) | Transformer, language-model generation, and classification architecture |
| [src/train.py](src/train.py) | Data loading, fine-tuning, validation, and checkpoint handling |
| [tests/hw2_test.py](tests/hw2_test.py) | Forward-pass, numerical comparison, sampling, and classification checks |
| [data/](data/) | Pre-tokenized samples and course-provided classification splits |
| [readme.pdf](readme.pdf) | Original course assignment |

## Setup and evaluation

From the repository root, install the specified dependencies in a virtual environment:

```bash
python -m pip install -r requirements.txt
```

The test suite includes comparisons against the reference GPT-2 implementation. The custom architecture uses PyTorch; the reference test code uses Hugging Face Transformers.

```bash
pytest tests/hw2_test.py -v
```

The full test suite and fine-tuning require the original course checkpoint at `checkpoints/gpt2_model.pth`. The training script expects the course's Google Colab Drive paths for logs and a model backup; mount Drive before running or adjust those paths for a local environment.

```bash
python src/train.py
```

The script computes held-out validation accuracy and saves the best model checkpoint. Trained checkpoints, experiment logs, and final measured accuracy are not included in the public repository.

## Acknowledgment

Course project for Columbia University COMS W4705 (Natural Language Processing), Spring 2026. The assignment materials, tests, and pre-tokenized datasets were provided by the course; the model and training implementation are the project work.
