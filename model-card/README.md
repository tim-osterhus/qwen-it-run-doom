---
base_model: prism-ml/Ternary-Bonsai-2-4B-gguf
tags:
  - gguf
  - bonsai
  - doom
  - research
---

# qwen-it-run-doom

**Draft model card. Weights are pending.**

qwen-it-run-doom is a research project exploring what a Bonsai 2 4B checkpoint can compute on unmodified Prism. The workload executes DOOM game tics and renders 80×50 indexed frames. The project uses Freedoom assets and checks gameplay state and output against PrBoom+.

## What has been verified

- One continuing E1M4 demo frame, 1020, matched the PrBoom+ framebuffer on a GTX 1080 and stock Prism b12128. The run used 12,669 positions and took 76.19 seconds.
- The next two tics on a forward-then-turn branch matched PrBoom+ on CPU, including thinker order, RNG, and every indexed pixel. This experiment used CPU draw generation and an emulation of the stock sampler.
- Arbitrary live play, model-generated draw requests for the new branch, and Bonsai-as-player are still under development.

## Intended use

The intended weights are research artifacts for a pinned stock Prism runtime, a typed game-state harness, and the matching assets. The release will document exact file hashes, compatibility, provenance, licensing, and reproduction steps after live gameplay qualifies.

## Code and evidence

[GitHub repository](https://github.com/tim-osterhus/qwen-it-run-doom) · [Upstream Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) · [Prism runtime](https://github.com/PrismML-Eng/llama.cpp)
