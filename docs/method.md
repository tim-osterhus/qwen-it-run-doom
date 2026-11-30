# Method and development status

## How the guest runs

The host gives stock Prism b12128 a Bonsai 2 4B compute checkpoint, a typed carry from the previous tic, and a four-byte short-tic command. Circuit ports compute player motion, ordered thinker updates, and other state transitions. A complete publication carries world state, RNG, clock, and camera into subsequent work. Rendering derives wall, plane, sprite, weapon, and HUD draws from that state. The sampler reads packed assets and colormaps and writes the 80×50 indexed framebuffer. The host presents the frame and issues the next command through the session boundary.

The reference uses a pinned PrBoom+ build and Freedoom data. Separate traces record the commands, thinker dispatch and callback order, RNG draws, per-destination store order, and indexed pixels. Comparisons include duplicate and stale-parent controls. Native outputs serve as comparison data for the CPU continuation.

## How the work got here

1. **Individual operations.** Early tests measured strip sampling, fixed-point player thrust, collision cross products, and ordered actor movement on the stock layout.
2. **Frame 1000.** The player and thinkers advanced one captured E1M4 tic. The renderer work covered BSP traversal, clipping, wall and plane sampling, overlays, and publishing 4,000 indexed pixels.
3. **Continuing frames.** The original demo route produced consecutive frames and preserved the typed carry. Frame 1020 was verified end to end on Bonsai 2 4B, a GTX 1080, and stock Prism b12128 at 12,669 positions and 76.1886 seconds.
4. **Changed input.** The CPU circuit qualification started from the stock frame 1020 carry and applied forward input at tic 1021 and a turn at 1022. The turn consumed the CPU-produced world and RNG from 1021. Source-based CPU code generated 443 then 442 draw requests. CPU Bonsai sampler evaluation produced 5,012 then 4,952 indexed writes, with all output pixels and per-pixel store ordering matching the independent native run. Changing the second action to coast changed 2,861 pixels. Giving the same turn a backward parent changed 1,988.
5. **Live navigation.** Both routes from tic 1020, Forward → Turn and Backward → Turn, ran through the Odysseus fork on the GTX 1080. All four frames matched PrBoom+ within 17,000 positions and 90 seconds. [Navigation verification](e1m4-navigation.md)
6. **Prepared E1M4 route.** Stock Prism on a GTX 1080 matched 149 consecutive displays against PrBoom+, covering a door, a lift, pickups, and an imp fight. Earlier isolated checks covered the weapon, active door, sound portal, and attack and no-attack controls. [Combat verification](e1m4-combat.md)
7. **Normal-spawn navigation.** Two Colab L4 routes carried stock gameplay from the same normal spawn through tics 764 and 479 with vision-selected controls. Both ended before intermission. [Colab verification](e1m4-colab.md)

## Reproducing a release

The checked-in CPU replay verifier runs with Python alone. The stock build guide covers the draw builders and launcher preflight. Hugging Face hosts the split gameplay weights and a pinned Linux fixture for the normal E1M4 spawn and one vision-selected turn. The fixture uses prepared packets, and the extended Colab campaign requires its own host tooling and command tapes. The Bonsai port documents the QwenPU lineage and the base checkpoint and runtime identities. [CPU build guide](stock-forward-turn.md) · [Opening replay instructions](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/README.md) · [Bonsai port](https://github.com/tim-osterhus/qwenpu-bonsai/blob/main/docs/STANDARD-STOCK-LAYOUT.md)

The published frame 1020 measurement was above the original one-minute target. The earlier GTX 1080 interactive qualification measured command release through indexed publication against a 90-second target. The later Colab runs measured from before the chooser call through host acceptance against a 180-second limit.
