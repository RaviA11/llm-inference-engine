# Phase 1 · Follow a token through the decoder

**First question** — If two inputs begin with the same two tokens, should their first two output vectors match even if every later token differs?

Predict the answer before running anything. The entire first milestone gives you ways to test your prediction. This is a small Llama-style architecture with randomly initialized parameters. Its outputs have no trained language meaning.

## Session 1 · Run the example and read the model

From the extracted llm-inference-engine directory, use Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/run_forward_pass.py --trace
python -m pytest -q
```

If you have already installed the project, reactivate the environment and run only the last two commands. Open the project directory in VS Code. Select the .venv interpreter and put a breakpoint in Decoder.forward.

**Read in this order**

1. **scripts/run_forward_pass.py** builds one model and runs two sequences together. The seed controls initialization. eval() selects evaluation behavior and inference_mode() disables gradient tracking for the demo. The model itself can still participate in autograd.
2. **src/engine/config.py** defines dimensions. The dataclass decorator creates an initializer from the annotated fields. After that initializer assigns values it calls __post_init__ to check invariants. The head_dim property is calculated each time you read it. Try ModelConfig(heads=3) and explain the error.
3. **src/engine/model.py** assembles the decoder. Decoder inherits from nn.Module. Calling super().__init__() prepares PyTorch to register parameters and child modules. Assigning an embedding to self.embedding makes it a child module. This is composition. ModuleList makes each block visible to parameters(), state_dict() and device transfers. A plain Python list would hide those modules from registration.
4. **src/engine/layers.py**, **rope.py**, then **attention.py** contain the math. Come back to Block.forward after reading them.
5. **tests/test_engine.py** gives executable expectations. Start with test_prefix_and_batch_independence.

Call model(ids) so PyTorch runs its module machinery, including the tracing hooks. Calling model.forward(ids) directly bypasses hooks on that module. The trace shows module outputs. Functional operations like additions and softmax have no separate module hook.

### Map the dimensions

The two rows are [1, 7, 9, 3] and [1, 7, 5, 2]. Treat each number as a vocabulary index. By comparison, a classifier in your thesis took one image representation and produced one vector of class scores. This decoder produces a vector of vocabulary scores at **every position**.

| Quantity | Shape in this example | Interpretation |
|---|---|---|
| IDs | (2, 4) | Two sequences of four integers |
| Embedding | (2, 4, 128) | A learned row for each ID |
| Query projection before splitting | (2, 4, 128) | Four heads with 32 channels each |
| Key or value projection | (2, 4, 64) | Two heads with 32 channels each |
| Keys after splitting | (2, 2, 4, 32) | Batch, KV heads, positions, channels |
| Attention scores | (2, 4, 4, 4) | Batch, query heads, query positions, key positions |
| Joined attention | (2, 4, 128) | Ready for the residual addition |
| Each feedforward expansion | (2, 4, 352) | Gate or value branch |
| Final logits | (2, 4, 256) | One score per vocabulary entry |

The example has four heads and four positions, so a mistaken transpose can go unnoticed. Change the prompt length to five and predict the new score shape before running it. The answer is (2, 4, 5, 5).

For next-token prediction after the entire prompt, use logits[:, -1, :]. The first output row at position zero has seen only token 1. It predicts what comes after 1. Token 7 would be its training target here. During training you would shift targets by one position. No training happens in this demo.

## Session 2 · Reconstruct one block

**RMSNorm.** For one vector x of width d, compute y = w ⊙ x / sqrt(sum(x²)/d + ε). Each token has its own denominator, and all tokens share the same learned vector w. With x = (3, 4), unit weights and negligible epsilon, the denominator is sqrt(12.5). No mean subtraction occurs. Reimplement this on a separate scratch tensor and compare against torch.nn.functional.rms_norm.

**Rotary positions.** For channel pair j of head width D at position p, use angle θ = p / base^(2j/D). Rotate (a, b) to (a cos θ − b sin θ, a sin θ + b cos θ). The two cross terms cancel in the squared norm. Because R(p)ᵀR(q) = R(q−p), the query-key dot product encodes relative position. Position zero is unchanged. Only Q and K rotate. The sine and cosine tables are registered buffers so they move with the model. They are reproducible and excluded from checkpoints. A future checkpoint using split-half pairs will need compatible layout handling.

**Grouped-query attention.** Heads 0 and 1 share key/value head 0. Heads 2 and 3 share head 1. This explains repeat_interleave along dimension 1. Repeating the entire head dimension in order would produce 0,1,0,1 and silently change the mapping. Sharing reduces the projection sizes. A future cache can store fewer KV heads. This version still expands them for attention.

**Causality.** Compute softmax(QKᵀ / sqrt(D) + mask)V. Under the simplifying assumption of independent unit-variance components, a dot product of D terms has variance D. Scaling by sqrt(D) keeps the variance near one. The mask adds negative infinity above the diagonal. At position 1 only positions 0 and 1 receive weight. If both scores are zero there, the result is the average of their values. The shared-prefix prediction is therefore yes. The two rows must agree through position 1, within numerical tolerance.

**SwiGLU and residuals.** The feedforward branch computes down(SiLU(gate(x)) ⊙ up(x)). All three projections are learned. Multiplication is elementwise. The down projection restores width 128 so residual addition works. One block computes h = x + attention(norm₁(x)), then output = h + feedforward(norm₂(h)). Each branch gets its own learned normalization weights.

### Resource accounting exercise

With no biases, the embedding and output head each use 256 × 128 weights. The attention projections use 128 × (128 + 64 + 64 + 128) = 49,152 weights per block. The feedforward projections use 3 × 128 × 352 = 135,168. Add two sets of 128 normalization weights per block and a final 128. The total is 434,816 parameters, about 1.66 MiB of FP32 weights. Runtime memory also includes buffers, temporary tensors and framework overhead.

Try doubling the sequence length. The attention score tensor has four times as many entries. The parameter count stays fixed. Explain why this does not predict an exact fourfold runtime increase.

## Session 3 · Try to break it

Run each experiment in a separate local edit. Undo your edit after observing the failure.

| Edit or command | Predict first | Evidence to collect |
|---|---|---|
| Change triu(1) to triu(2) | Which token becomes visible? | Run the prefix test. The next position leaks. |
| Set kv_heads to 1, 2, then 4 | Which weights change size? | Record total parameters and key projection widths. |
| Change the final input token | Which logits can change? | Compare earlier outputs with torch.testing.assert_close. |
| Replace ModuleList with a plain list of blocks | Why can CPU forward still work? | Compare parameter counts and state_dict keys. Restore ModuleList before MPS. |

```bash
python -m pytest -q -k 'prefix or group_mapping or attention_reference'
python scripts/run_forward_pass.py --device mps --trace
python -m pytest -q -k mps
```

The MPS check transfers the same weights to Apple GPU and compares logits with CPU results using tolerances. A skipped MPS test means the backend was unavailable. Record device, PyTorch version, input shape, prediction, observation and explanation in your notes. For future timings, synchronize MPS before starting and stopping the clock. Disable tracing for timing.

**Independent contribution** — Add a test with zero queries and keys and scalar values 2, 4, 9. Hand-calculate the expected causal averages first. You should obtain 2, 3, 5. Explain why this test can catch a mask error even if output shapes are correct.

## CS336 reading map

Use [Stanford CS336](https://cs336.stanford.edu/) and [Assignment 1](https://github.com/stanford-cs336/assignment1-basics). Follow topics because editions can vary. This project uses PyTorch primitives and its own tests. It does not implement Stanford’s assignment adapters.

| Study target | Read or watch | Return to the code |
|---|---|---|
| IDs and vocabulary | Lecture 1 on tokenization and Assignment 1 tokenizer overview | Explain what nn.Embedding expects. Save BPE implementation for later. |
| Tensor shapes | Lecture 2 on PyTorch and resource accounting | Reproduce the parameter count without running Python. |
| Decoder structure | Lecture 3 and the Assignment 1 transformer section, including RMSNorm, RoPE, SwiGLU and attention | Draw Block.forward and write the mask from memory. |
| Head sharing | Lecture 4 on attention variants and [the GQA paper](https://arxiv.org/abs/2305.13245) | Explain the three kv_heads settings. |
| Preparation for later phases | Lecture 10 on inference | Identify which operations recompute earlier positions when a token is appended. |

For Python, use Fluent Python, second edition, chapter 5 for dataclasses and chapter 12 for inheritance. Look up [PyTorch Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) for registration and hooks, and [scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) for the test oracle.

## Ready for Phase 2?

You should be able to explain why a correct model still produces nonsense, locate the first point where positions exchange information, and show why the prefix test is stronger than checking tensor shapes. Phase 2 will need a matching tokenizer, pretrained weights, architecture settings and a reference-logit comparison before interpreting generated text.
