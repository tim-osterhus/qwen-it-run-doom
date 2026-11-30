---
license: apache-2.0
base_model: prism-ml/Ternary-Bonsai-2-4B-gguf
tags:
  - gguf
  - bonsai
  - doom
  - research
---

# qwen-it-run-doom

Modified Bonsai 2 4B workers execute gameplay operations and sample 80×50 indexed frames in stock Prism. A separate upstream vision checkpoint chooses from host-defined controls. The host computes map geometry and projection, schedules draws, runs some gameplay callbacks, and coordinates the workers. PrBoom+ with Freedoom assets provides the comparison.

## Weights and opening replay

The release includes three gameplay GGUF primaries for the startup ticker, opening turn ticker, and indexed sampler. They share a single language companion GGUF. The Linux fixture uses pinned packets with stock Prism b12128, plus the pinned upstream Bonsai 2 4B vision model and projector. It runs normal-spawn tic 1 and, in a separate invocation, lets vision choose Turn Left or Turn Right from the saved tic 1 frame. The historical L4 run chose Turn Right and matched the PrBoom+ successor. The fixture uses the supplied references when checking results. [Replay instructions](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/README.md) · [Fixture manifest](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/manifest.json) · [Fixture archive](https://huggingface.co/millrace-ai/qwen-it-run-doom/resolve/main/repro/e1m4-opening-l4-b12128.tar.gz)

The release also includes 17 additional ticker and helper primaries used by the accepted Colab routes. They use the same language companion. Reproducing the extended campaign requires host tooling and command tapes outside the opening fixture. [Route-worker inventory](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/route-workers.json)

For a fixed snapshot, download from a Hugging Face commit revision. The SHA-256 of this release's fixture manifest is `0ac5f63bb1a774da087016929065b01919db4c12b319ffed5a63e7ba78f583a9`.

The modified Bonsai weights are available under Apache-2.0. Freedoom-derived material, including assets encoded in models or replay packets, retains Freedoom's upstream terms. The bundled Prism headers use the MIT license. The original project harness is supplied to run the fixture and has no separate source-code license. [Attribution and changes](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/CHANGES.md) · [Bonsai notice](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/NOTICE.txt) · [Freedoom license](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/licenses/Freedoom-COPYING.adoc)

## What has been verified

- **Normal-spawn E1M4 on Colab.** Two routes started at the same normal Freedoom E1M4 spawn on an NVIDIA L4 with stock Prism b12128. Route A reached tic 764 after 224 accepted vision choices. Route B reached tic 479 after 135, opening and reversing a door and later reaching sectors 18 and 19. Each choice offered 8–11 controls and published one frame. Independent PrBoom+ replay matched the compared typed state and ordered RNG on all 1,241 simulated tics and all 4,000 indexed pixels and per-address write sequences on each of the 359 publications after spawn. The largest publication used 6,360 positions. The longest took 171.11 seconds from the start of the decision through host acceptance. Both routes ended before intermission. Full entry-to-exit free play remains unverified. [Colab results](https://github.com/tim-osterhus/qwen-it-run-doom/blob/main/docs/e1m4-colab.md)
- **Prepared gameplay.** Stock Prism b12128 on a GTX 1080 carried 149 consecutive E1M4 displays from 1024 to 1172, covering a door, a lift, pickups, and an imp fight. All indexed frames and per-pixel write sequences matched PrBoom+. The prepared route used up to 5,948 positions and up to 82.45 seconds from command release to indexed publication. The host computes geometry, generates draw descriptors, and runs some gameplay callbacks from source. Stock Prism performs indexed sampling. [Hardware receipts](https://github.com/tim-osterhus/qwen-it-run-doom/blob/main/evidence/stock-hardware/e1m4-route-opening.json)
- **Live navigation.** Forward → Turn and Backward → Turn both advanced from the same accepted display 1020 and carried the first move's state into the turn. The stock runs matched the compared typed state, thinker and RNG order, and full framebuffer. [Navigation receipts](https://github.com/tim-osterhus/qwen-it-run-doom/blob/main/evidence/stock-hardware/e1m4-navigation.json)
- **Vision-driven turns.** An upstream Bonsai 2 4B vision checkpoint read the latest accepted image. Separate modified checkpoints executed gameplay stages. A standalone console verified three turns through a door sequence with one admitted command at a time. [Vision experiment details](https://github.com/tim-osterhus/qwen-it-run-doom#bonsai-vision)
- **Packet 4 self-play.** On the GTX 1080 with stock Prism b12128 and host BSP, wall projection, and draw scheduling, two vision-selected branches started from E1M4 display 1114. Each turn offered two host-prepared choices. The branches shared 25 accepted turns, selected Fire and Wait from the same live parent at display 1140, and each made 20 further decisions through display 1160. A fresh PrBoom+ replay matched all 46 turns of both branches on typed state, ordered RNG, all 4,000 indexed pixels, and per-address write history. The head frames differ at 2,372 pixels. Post-fork moves used up to 6,875 positions and up to 176.32 seconds from selected-move preparation to indexed publication. Continuously timed turns took up to 355.4 seconds from observation to indexed publication. [Packet 4 summary](https://github.com/tim-osterhus/qwen-it-run-doom/blob/main/evidence/stock-hardware/e1m4-packet4-self-play.json)

## Intended use

The gameplay GGUFs are inputs to a host runner with a compatible starting snapshot. Broader input, camera, and weapon coverage and full-loop throughput remain open.

## Code and evidence

[GitHub repository](https://github.com/tim-osterhus/qwen-it-run-doom) · [Upstream Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) · [Prism runtime](https://github.com/PrismML-Eng/llama.cpp)
