---
base_model: prism-ml/Ternary-Bonsai-2-4B-gguf
tags:
  - gguf
  - bonsai
  - doom
  - research
---

# qwen-it-run-doom

**Research status. Modified gameplay weights and a portable live package are pending.**

qwen-it-run-doom explores what a Bonsai 2 4B checkpoint can compute in stock Prism. The project runs DOOM game tics and renders 80×50 indexed frames using Freedoom assets. Game state and output are compared with PrBoom+.

## What has been verified

- **Prepared gameplay.** Stock Prism b12128 on a GTX 1080 carried 149 consecutive E1M4 displays from 1024 to 1172, covering a door, a lift, pickups, and an imp fight. All indexed frames and per-pixel write sequences matched PrBoom+. The prepared route used up to 5,948 positions and up to 82.45 seconds from command release to indexed publication. The host computes geometry, generates draw descriptors, and runs some gameplay callbacks from source. Stock Prism performs indexed sampling. [Hardware receipts](https://github.com/tim-osterhus/qwen-it-run-doom/blob/main/evidence/stock-hardware/e1m4-route-opening.json)
- **Live navigation.** Forward → Turn and Backward → Turn both advanced from the same accepted display 1020 and carried the first move's state into the turn. The stock runs matched the compared typed state, thinker and RNG order, and full framebuffer. [Navigation receipts](https://github.com/tim-osterhus/qwen-it-run-doom/blob/main/evidence/stock-hardware/e1m4-navigation.json)
- **Vision-driven turns.** An upstream Bonsai 2 4B vision checkpoint read the latest accepted image. A separate modified checkpoint ran gameplay. A standalone console verified three turns through a door sequence with one admitted command at a time. A separate 20-turn experiment on the GTX 1080 used stock Prism b12128 with host BSP, wall projection, and draw scheduling. It offered two prepared choices per turn and matched a fresh PrBoom+ replay of Bonsai's selected commands through display 1134. Turns took about 121–218 seconds from the start of menu preparation to indexed publication, including the vision decision. [Vision experiment details](https://github.com/tim-osterhus/qwen-it-run-doom#bonsai-vision)

## Intended use

The intended weights are research artifacts for a pinned stock Prism runtime, a typed game-state harness, and matching assets. The current results cover prepared gameplay and bounded action menus. Goal-dependent route divergence and autonomous combat are under investigation.

## Code and evidence

[GitHub repository](https://github.com/tim-osterhus/qwen-it-run-doom) · [Upstream Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) · [Prism runtime](https://github.com/PrismML-Eng/llama.cpp)
