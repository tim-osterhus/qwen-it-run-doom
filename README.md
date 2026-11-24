# qwen-it-run-doom

Can a Bonsai checkpoint execute and render DOOM through stock Prism? This project ports gameplay and rendering operations into Bonsai 2 4B and compares the resulting state and indexed frames against PrBoom+.

## Current result

On a GTX 1080, the stock Prism b12128 demo route reached E1M4 frame 1020. That frame took 76.19 seconds and 12,669 positions. The CPU continuation then took a new forward command and a turn, carrying the updated world and RNG between them. It matched PrBoom+ on 329 thinker dispatches per tic, 14 then five RNG draws, and all 4,000 indexed pixels per frame. That continuation used a source-based draw generator and CPU evaluations of the Bonsai circuits.

![CPU qualification frames after moving forward and turning](evidence/forward-turn.png)

## Run the evidence check

Python 3.10 or later is sufficient. From a checkout:

```sh
python verify_evidence.py
python -m unittest discover -s tests
```

The verifier checks the recorded state and canonical draw operands against the pinned native trace, compares per-pixel store sequences, rebuilds both framebuffers, and checks that the turn is distinguishable from the coast and stale-parent controls.

## Build the forward-then-turn draw path

The repo contains the CPU circuit builders, a launch-plan preflight, and a journaled command launcher for stock Prism b12128. The builders and journal use the existing Step 4B research source tree. The preflight runs from a fresh checkout and emits the two-command plan without loading a checkpoint.

```sh
python -B -m runtime.stock_launcher
```

See [Stock Prism build and preflight](docs/stock-forward-turn.md) for the CPU reproduction, verified draw stages, and remaining hardware work.

- [Method, architecture, and development history](docs/method.md)
- [Autonomous controller experiment](docs/autoplay.md)
- [Hugging Face model card and future weights](https://huggingface.co/millrace-ai/qwen-it-run-doom)

This work uses [Bonsai by Prism ML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf), [Prism llama.cpp](https://github.com/PrismML-Eng/llama.cpp), [PrBoom+](https://github.com/coelckers/prboom-plus), and [Freedoom](https://freedoom.github.io/). The compute port builds on [Qwenputer](https://github.com/divagr18/qwenputer) and [QwenPU](https://github.com/divagr18/QwenPU). The evidence uses Freedoom assets. Instructions for obtaining and verifying required artifacts will accompany the runtime package.
