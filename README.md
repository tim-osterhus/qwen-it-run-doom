# qwen-it-run-doom

Bonsai played DOOM while parts of the game ran inside Bonsai model weights

Bonsai chose 359 moves across two runs. Every resulting frame matched an independent DOOM engine replay pixel for pixel. Both runs ended partway through the level. [Watch the recorded runs](https://huggingface.co/millrace-ai/qwen-it-run-doom#first-doom-runs)

[![Preview of Bonsai playing DOOM on Route A](media/doom-route-a-preview.gif)](https://huggingface.co/millrace-ai/qwen-it-run-doom#first-doom-runs)

An unmodified Bonsai vision checkpoint looks at the latest game frame and picks a move from the controls the CPU runner offers. Separate modified Bonsai 2 4B checkpoints execute selected gameplay routines and sample pixels for the 80×50 frames through stock Prism. The CPU runner handles map geometry, projection, draw scheduling, and some gameplay logic. The runner also predicts each step, checks the results returned by the modified checkpoints against that prediction, and uses their outputs to assemble the next game state. PrBoom+ with Freedoom assets provides the independent replay.

## Current result

Two vision-directed routes started at the normal Freedoom E1M4 spawn on a Colab NVIDIA L4 with stock Prism b12128. Route A reached tic **764** after **224 accepted vision choices**. Route B reached tic **479** after **135**, opening and reversing a door and later reaching sectors 18 and 19. Each choice offered 8–11 controls and published one frame, sometimes after holding a command for several tics. Independent PrBoom+ replay matched the compared typed state and ordered RNG on all **1,241 simulated tics** and all 4,000 indexed pixels and per-address write sequences on each of the **359 publications** after spawn. Both routes ended before intermission. Full entry-to-exit free play remains unverified. [Colab results](docs/e1m4-colab.md)

## Weights and opening replay

The Hugging Face release contains the startup ticker, opening turn ticker, indexed sampler, and their shared language GGUF. The Linux fixture runs the normal spawn and a separate vision-selected turn from the saved spawn frame using pinned packets and stock Prism b12128. The historical L4 run offered Turn Left and Turn Right, chose **Turn Right**, and matched the PrBoom+ successor. [Replay instructions](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/README.md) · [Fixture and dependency manifest](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/manifest.json)

The release also includes 17 additional ticker and helper primaries from the accepted Colab routes. The runnable fixture covers the opening; reproducing the extended campaign requires its host tooling and command tapes. [Route-worker inventory](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/route-workers.json)

## Run or watch in the standalone console

From a checkout with Python 3.10 or later, run `python -m console` and open `http://127.0.0.1:8000/`. **Autoplay** steps through the bundled Forward → Turn demo. **Replay** can play or scrub through all 359 audited post-spawn publications from the two Bonsai-directed Colab routes. Both work offline with no GPU or Odysseus installation. With Linux, an NVIDIA L4, and the prepared Hugging Face opening fixture, the same console can run one fresh Bonsai vision choice in stock Prism. [Console instructions](docs/console.md)

## Earlier GTX 1080 results

On a GTX 1080 with stock Prism b12128, the prepared E1M4 route carried game state through **149 consecutive displays, 1024–1172**. It opened a door, rode a lift, collected supplies, and defeated an imp. Every display matched PrBoom+ on all 4,000 indexed pixels and the write order at each pixel. The highest charge was 5,948 positions. The longest interval from command release to indexed publication was 82.45 seconds. The host computes geometry, generates draw descriptors, and runs some gameplay callbacks from source, including late weapon cooldown. Stock Prism performs indexed sampling. [Hardware receipts](evidence/stock-hardware/e1m4-route-opening.json) · [Route details](docs/e1m4-combat.md)

Two shorter live navigation branches start at the same accepted display 1020. **Forward → Turn** and **Backward → Turn** each carry the first move's emitted state into the turn. The stock runs match the compared typed state, thinker and RNG order, and full framebuffer against PrBoom+. [Navigation receipts](evidence/stock-hardware/e1m4-navigation.json) · [Navigation guide](docs/e1m4-navigation.md)

## Bonsai vision

A standalone console used a separate upstream Bonsai 2 4B vision checkpoint to read the latest accepted image and select an admitted command. The GTX 1080 run accepted **Use → Turn right → Forward** at displays 1072–1074. This door sequence offered one command per state. All three successors matched the compared state and all 4,000 pixels. Command release to indexed publication took 24.73–26.87 seconds per turn. The console waited about 86–138 seconds per turn, including vision, worker preparation, and verification.

### Packet 4 self-play

A GTX 1080 experiment ran two vision-selected branches on stock Prism b12128 with host BSP, wall projection, and draw scheduling. Each turn offered the vision checkpoint two host-prepared choices. Both branches started from the accepted E1M4 checkpoint at display 1114 and shared the same 25 accepted turns through display 1139. At display 1140 one branch selected Fire and the other selected Wait from the same live parent. Each branch then made **20 further decisions through display 1160**. The Fire branch made 20 aim adjustments. The Wait branch waited twice, selected Fire at display 1143, and used turns and aim adjustments later in the run.

A fresh PrBoom+ replay of each sealed command log matched all 46 turns of both branches. Each turn matched the compared typed state, ordered RNG, all 4,000 indexed pixels, and the write history at each pixel address. In the Fire branch, the shot selected at display 1140 discharged at display 1143, landed seven pellets, and took the imp from 60 to −5 health. The two head frames at display 1160 differ at 2,372 of 4,000 pixels.

Across the 40 accepted post-fork moves, the highest stock frame charge was 6,875 positions. The longest interval from selected-move preparation to indexed publication was 176.32 seconds. The 37 post-fork turns with continuous timing records took up to 355.4 seconds from observation through menu preparation and the vision decision to indexed publication. [Packet 4 summary](evidence/stock-hardware/e1m4-packet4-self-play.json)

The tested controls and weapon states cover part of the game. Broader input, camera, and weapon coverage and full-loop throughput remain open.

## Check the original CPU replay

The replay verifier uses Python's standard library. Run it from a checkout.

```sh
python verify_evidence.py
python -m unittest discover -s tests
```

The verifier checks the original CPU Forward → Turn replay at displays 1021–1022. It checks the recorded state and draw operands against the pinned native trace, compares per-pixel store sequences, rebuilds both framebuffers, and checks the coast and backward-turn controls. The hardware receipts linked above record separate runs. Tests that require local hardware fixtures skip when those fixtures are unavailable.

## Build the forward-then-turn draw path

The repo contains the CPU circuit builders, a launch-plan preflight, and a journaled command launcher for stock Prism b12128. The builders and journal use the existing Step 4B research source tree. The preflight runs from a fresh checkout and emits the two-command plan without loading a checkpoint.

```sh
python -B -m runtime.stock_launcher
```

See [Stock Prism build and preflight](docs/stock-forward-turn.md) for the CPU reproduction and original draw-stage qualification.

- [Method, architecture, and development history](docs/method.md)
- [Hugging Face model card and weights](https://huggingface.co/millrace-ai/qwen-it-run-doom)

This work uses [Bonsai by Prism ML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf), [Prism llama.cpp](https://github.com/PrismML-Eng/llama.cpp), [PrBoom+](https://github.com/coelckers/prboom-plus), and [Freedoom](https://freedoom.github.io/). The compute port builds on [Qwenputer](https://github.com/divagr18/qwenputer) and [QwenPU](https://github.com/divagr18/QwenPU). The evidence uses Freedoom assets.

The project's original source has no separate license grant. The notices list the terms for the third-party components. [Third-party notices](THIRD_PARTY_NOTICES.md)
