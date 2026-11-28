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
- **Vision-driven turns.** An upstream Bonsai 2 4B vision checkpoint read the latest accepted image. Separate modified checkpoints executed gameplay stages. A standalone console verified three turns through a door sequence with one admitted command at a time. [Vision experiment details](https://github.com/tim-osterhus/qwen-it-run-doom#bonsai-vision)
- **Packet 4 self-play.** On the GTX 1080 with stock Prism b12128 and host BSP, wall projection, and draw scheduling, two vision-selected branches started from E1M4 display 1114. Each turn offered two host-prepared choices. The branches shared 25 accepted turns, selected Fire and Wait from the same live parent at display 1140, and each made 20 further decisions through display 1160. A fresh PrBoom+ replay matched all 46 turns of both branches on typed state, ordered RNG, all 4,000 indexed pixels, and per-address write history. The head frames differ at 2,372 pixels. Post-fork moves used up to 6,875 positions and up to 176.32 seconds from selected-move preparation to indexed publication. Continuously timed turns took up to 355.4 seconds from observation to indexed publication. [Packet 4 summary](https://github.com/tim-osterhus/qwen-it-run-doom/blob/main/evidence/stock-hardware/e1m4-packet4-self-play.json)

## Intended use

The gameplay build uses split GGUFs with a shared language shard, a host runner, and a compatible starting snapshot. The portable release package is pending. The current results cover prepared gameplay and bounded action menus. Open-ended entry-to-exit play, broader input, camera, and weapon coverage, and full-loop throughput remain open.

## Code and evidence

[GitHub repository](https://github.com/tim-osterhus/qwen-it-run-doom) · [Upstream Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) · [Prism runtime](https://github.com/PrismML-Eng/llama.cpp)
