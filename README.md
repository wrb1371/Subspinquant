# SubSpinQuant

SubSpinQuant learns a small orthogonal rotation at each attention and feed-forward residual position. A shared SpinQuant basis connects the positions. The compiler retains the full joint subspace of adjacent rotations, so a node dimension of `k` yields a fixed shortcut width of `2k`. After GPTQ, a two-dimensional rotation aligns each key head and its query heads before key quantization.

## Installation

Use Python 3.11 on Linux with a CUDA GPU that supports BF16. Run the commands from the repository root in a clean environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/SpinQuant.git SpinQuant
git -C SpinQuant checkout 8f47aa3f00e8662caf1a484153920a07e5281c3a
python -m unittest discover -s tests -v
```

You can also set `SPINQUANT_ROOT` to an existing checkout at that revision. The test suite includes a small randomly initialized Llama model. The integration test and kernel tests require CUDA.

## Prepare a model

Use a local Hugging Face Llama 2 or Llama 3 family checkpoint with bias-free projections and its tokenizer. The calibration input is the raw WikiText-2 training split in Parquet format with a `text` column. Keep the original row order and empty rows. The loader joins rows with two newlines.

```bash
export MODEL=./models/Meta-Llama-3-8B
export RUN=./runs/llama3-w3-seed0
python -m subspinquant prepare --model "$MODEL" --output "$RUN" \
    --train data/wikitext2_train.parquet --bits 3 --seed 0 --k 16
```

Use `--bits 4` and a different output directory for W4A4KV4. The default run trains the shared basis and value rotations for 100 updates, then freezes them and trains the local factors for another 100 updates. Each stage accumulates eight 2,048-token windows per update. GPTQ uses 128 training windows in the fused bases with activation and KV quantization disabled. The final pass fits grouped Q/K rotations from the first 512 tokens of 32 training windows with the quantized weights held fixed.

Repeat the same command to resume. Use one writer per run directory. Training checkpoints are saved every ten updates and at the end of each stage. GPTQ saves each layer and replays completed layers on restart. Keep `config.json` and the `deployment/` directory together for inference. The original model supplies the embedding and output head.

For a quick pipeline check, use a fresh run directory and append `--steps 2 --accum 1 --length 128 --gptq-samples 8`.

## Inference and evaluation

```bash
python -m subspinquant generate --model "$MODEL" --output "$RUN" \
    --prompt "The capital of France is" --tokens 32
python -m subspinquant evaluate --model "$MODEL" --output "$RUN" \
    --test data/wikitext2_test.parquet
```

The perplexity evaluator scores each full 2,048-token window with next-token labels. The optional zero-shot evaluator uses the task templates from lm-evaluation-harness 0.4.4. Supply one Parquet file per task, named `<task>.parquet`, using the datasets, splits and fields specified in [tasks.py](subspinquant/tasks.py) and the corresponding harness templates.

```bash
python -m pip install -r requirements-eval.txt
python -m subspinquant evaluate --model "$MODEL" --output "$RUN" \
    --tasks data/tasks --batch-size 4
```

## Implementation

- [Geometry](subspinquant/geometry.py) and [training](subspinquant/train.py) implement QR and Cayley factors, bounded node updates and exact shortcut compilation.
- [Export](subspinquant/export.py) and [deployment](subspinquant/deployment.py) fuse the learned bases, quantize the projections and restore the inference graph.
- [Alignment](subspinquant/alignment.py) fits the per-head planes and installs the paired post-RoPE transforms. The [Triton kernels](subspinquant/kernels/) include head-major and token-major Q/K transforms and optional FP16 residual operations.

The default inference path unpacks weight codes into BF16 for matrix multiplication. It simulates activation and KV quantization. Both 3-bit and 4-bit weights use two four-bit storage slots per byte on disk. Embeddings, the language modeling head and queries remain at high precision.

## Dependencies

This implementation uses [SpinQuant](https://github.com/facebookresearch/SpinQuant/tree/8f47aa3f00e8662caf1a484153920a07e5281c3a) for its Llama implementation, preprocessing, quantizers, optimizer and GPTQ solver. See the [upstream license](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/LICENSE). Obtain models and datasets under their respective terms.
