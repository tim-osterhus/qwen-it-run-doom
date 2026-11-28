# qwen-it-run-doom

Can a Bonsai checkpoint execute and render DOOM through stock Prism? This project ports gameplay and rendering operations into Bonsai 2 4B and compares the resulting state and 80×50 indexed frames against PrBoom+ using Freedoom assets.

## Current result

On a GTX 1080 with stock Prism b12128, the prepared E1M4 route carried game state through **149 consecutive displays, 1024–1172**. It opened a door, rode a lift, collected supplies, and defeated an imp. Every display matched PrBoom+ on all 4,000 indexed pixels and the write order at each pixel. The highest charge was 5,948 positions. The longest interval from command release to indexed publication was 82.45 seconds. The host computes geometry, generates draw descriptors, and runs some gameplay callbacks from source, including late weapon cooldown. Stock Prism performs indexed sampling. [Hardware receipts](evidence/stock-hardware/e1m4-route-opening.json) · [Route details](docs/e1m4-combat.md)

Two shorter live navigation branches start at the same accepted display 1020. **Forward → Turn** and **Backward → Turn** each carry the first move's emitted state into the turn. The stock runs match the compared typed state, thinker and RNG order, and full framebuffer against PrBoom+. [Navigation receipts](evidence/stock-hardware/e1m4-navigation.json) · [Navigation guide](docs/e1m4-navigation.md)

## Bonsai vision

A standalone console used a separate upstream Bonsai 2 4B vision checkpoint to read the latest accepted image and select an admitted command. The GTX 1080 run accepted **Use → Turn right → Forward** at displays 1072–1074. This door sequence offered one command per state. All three successors matched the compared state and all 4,000 pixels. Command release to indexed publication took 24.73–26.87 seconds per turn. The console waited about 86–138 seconds per turn, including vision, worker preparation, and verification.

### Packet 4 self-play

A GTX 1080 experiment ran two vision-selected branches on stock Prism b12128 with host BSP, wall projection, and draw scheduling. Each turn offered the vision checkpoint two host-prepared choices. Both branches started from the accepted E1M4 checkpoint at display 1114 and shared the same 25 accepted turns through display 1139. At display 1140 one branch selected Fire and the other selected Wait from the same live parent. Each branch then made **20 further decisions through display 1160**. The Fire branch made 20 aim adjustments. The Wait branch waited twice, selected Fire at display 1143, and used turns and aim adjustments later in the run.

A fresh PrBoom+ replay of each sealed command log matched all 46 turns of both branches. Each turn matched the compared typed state, ordered RNG, all 4,000 indexed pixels, and the write history at each pixel address. In the Fire branch, the shot selected at display 1140 discharged at display 1143, landed seven pellets, and took the imp from 60 to −5 health. The two head frames at display 1160 differ at 2,372 of 4,000 pixels.

Across the 40 accepted post-fork moves, the highest stock frame charge was 6,875 positions. The longest interval from selected-move preparation to indexed publication was 176.32 seconds. The 37 post-fork turns with continuous timing records took up to 355.4 seconds from observation through menu preparation and the vision decision to indexed publication. [Packet 4 summary](evidence/stock-hardware/e1m4-packet4-self-play.json)

These runs cover prepared routes and bounded action menus. Open-ended entry-to-exit play, broader input, camera, and weapon coverage, and full-loop throughput remain open. A portable gameplay release needs the split GGUFs or their exporters, the shared language shard, the host runner, and a compatible starting snapshot. The release package is pending.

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
- [Hugging Face model card and future weights](https://huggingface.co/millrace-ai/qwen-it-run-doom)

This work uses [Bonsai by Prism ML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf), [Prism llama.cpp](https://github.com/PrismML-Eng/llama.cpp), [PrBoom+](https://github.com/coelckers/prboom-plus), and [Freedoom](https://freedoom.github.io/). The compute port builds on [Qwenputer](https://github.com/divagr18/qwenputer) and [QwenPU](https://github.com/divagr18/QwenPU). The evidence uses Freedoom assets. Instructions for obtaining and verifying required artifacts will accompany the runtime package.
