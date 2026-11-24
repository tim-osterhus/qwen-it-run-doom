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
6. **Free-play probes.** The continuous native reference opens a door, picks up three items, and kills an imp. The stock weapon, active door, and sound portal now have isolated GTX 1080 checks. The attack and no-attack frames at display 1021 have composed CPU checks. The carried stock route remains an integration milestone. [Combat verification](e1m4-combat.md)

## Reproducing a release

The [checked-in evidence](../evidence) runs with Python alone. The [stock build guide](stock-forward-turn.md) covers the CPU draw builders and the launcher preflight. The project still needs a portable source and input manifest for the emitter, checkpoint export, PrBoom+ harness, and Odysseus live adapter. The shared QwenPU lineage and the base/runtime identities are documented in the [Bonsai port](https://github.com/tim-osterhus/qwenpu-bonsai/blob/main/docs/STANDARD-STOCK-LAYOUT.md). Model weights will be published through [Hugging Face](https://huggingface.co/millrace-ai/qwen-it-run-doom) after the live gameplay build qualifies.

The published frame 1020 measurement was above the original one-minute target. Current interactive qualification measures command release through indexed publication against a 90-second target.
