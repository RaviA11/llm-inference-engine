# LLM Inference Engine · Phase 1

Run a small decoder-only transformer from token IDs to next-token logits. The example needs no dataset, account, or downloaded weights. Its random weights make the predictions meaningless as language. This stage establishes a correctness baseline for later inference optimizations.

## Quick start on macOS

Use Python 3.12 in the directory containing this README. Installation downloads PyTorch and test dependencies. The example then runs offline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/run_forward_pass.py --trace
```

Expect 434,816 parameters, logits of shape (2, 4, 256) and a passed shared-prefix check. The guessed token IDs can vary by runtime. For Apple Silicon, run the same example on MPS.

```bash
python scripts/run_forward_pass.py --device mps --trace
python -m pytest -q -k mps
```

If MPS is unavailable, use CPU. In VS Code choose the interpreter inside .venv. A missing engine import usually means you skipped the editable install or selected the wrong interpreter.

## Scope

- Pre-normalized blocks, RMSNorm, adjacent-pair rotary positions, grouped-query causal attention and SwiGLU. Untied input and output weights.
- Inputs are equal-length, unpadded integer sequences. Positions start at zero. No padding mask, KV cache, tokenizer, checkpoint adapter, server or training loop yet.
- Attention materializes a quadratic score matrix. The implementation repeats shared keys and values for clarity. Input range validation synchronizes accelerators. Keep these costs in mind before timing it.

Read [the study guide](docs/phase-01-guide.md) and run the experiments before Phase 2. CPU CI runs the tests and example on pushes and pull requests.

## Version control

For a freshly unpacked archive, run these commands inside the project if you want to track your work locally.

```bash
git init -b main
git add .
git status --short
git commit -m "Implement and verify a causal decoder with grouped-query attention"
```

The ZIP contains source files only. No remote is configured.
