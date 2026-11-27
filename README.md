# TinyGPT Writer

**Live demo: https://mouryareddy5.github.io/tinygpt-writer/**

Train a GPT from scratch in your browser tab on any text you give it, then have it write in the same style. Training runs on your GPU through WebGL.

![TinyGPT Writer screenshot](docs/screenshot.jpg)

## What it does

1. **Data:** pick a built-in corpus (Shakespeare, baby names) or paste or upload your own `.txt`.
2. **Model:** choose layers (1–4), width (32–128), heads (2–8) and context length (16–96).
3. **Train:** watch the loss fall live. The default model reaches Shakespeare-like text in about 500 steps (around 15 seconds on a laptop GPU).
4. **Write:** give an optional prompt and sample with adjustable temperature.

## Architecture

A decoder-only transformer written directly with TensorFlow.js tensor ops:

- Token + learned positional embeddings
- Pre-LayerNorm blocks: causal multi-head self-attention → residual → MLP (4× width, GELU) → residual
- Final LayerNorm and an output head tied to the token embedding
- GPT-2-style init with residual projections scaled by 1/√(2L)
- Adam (β₁ = 0.9, β₂ = 0.99), lr 3e-3 with 100-step linear warmup, batch size 32
- Character-level vocabulary built from the training text

The default configuration (2 layers, width 64, 4 heads, context 48) has about 106k parameters.

## Tech

HTML, CSS, JavaScript and [TensorFlow.js](https://www.tensorflow.org/js) 4.22 (WebGL backend). No server: all training and generation happen locally in the browser.

## Run locally

```bash
python3 -m http.server
```

Then open http://localhost:8000.

## References

- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019)
- Vaswani et al., *Attention Is All You Need* (2017)

Part of [Mourya Reddy's portfolio](https://mouryareddy5.github.io/).
