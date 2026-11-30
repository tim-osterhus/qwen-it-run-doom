# Normal-spawn E1M4 on Colab

Two routes started at the same normal Freedoom E1M4 spawn and advanced on Colab with an NVIDIA L4 and stock Prism b12128. A separate upstream Bonsai 2 4B vision checkpoint read the last accepted frame and chose from a bounded command menu. Modified Bonsai gameplay workers executed ticker and rendering operations, including indexed sampling. The host handled map geometry, projection, and draw scheduling, ran some source-based gameplay callbacks, and orchestrated execution and acceptance.

## Accepted routes

| Route | Last tic | Simulated tics after spawn | Published frames after spawn | Max positions per publication | Max seconds through acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 764 | 763 | 224 | 3,994 | 129.29 |
| B | 479 | 478 | 135 | 6,360 | 171.11 |

Route A collected shells, picked up the placed shotgun, and carried the equipped weapon onward. Route B opened a normal door at tic 251, reversed it at tic 254, and later reached sectors 18 and 19 for the first time. The campaign ended before either route reached intermission. A separate L4 diagnostic started from a prepared exit-room state and matched the intermission frame's 4,000 pixels and 4,506 writes. It used 983 positions and took 8.76 seconds for simulation and rendering.

The vision receipts record 224 accepted choices on A (16 greedy, 208 with seeded sampling) and 135 on B (all with seeded sampling). Each menu offered Wait, Forward, Backward, both strafes, both turns, and Use. Menus could add two fine turns and Fire, depending on game state and runner version. Fire was available in 204 A choices and 118 B choices. Neither route selected it. Route B's simulation recorded six attack helper invocations. The neutral spawn tic and diagnostic commands are outside the choice counts.

Independent PrBoom+ replay followed the accepted command tapes. It matched the compared typed state, ordered thinker dispatch, and RNG journal on all 1,241 simulated tics after spawn. Each of the 359 published frames matched all 4,000 indexed pixels and the ordered writes at each pixel address. Across both routes, 882 tics repeated a previously chosen command as part of a hold.

The acceptance limits were 20,000 charged gameplay and render positions and 180 seconds per publication, aggregated across all tics in a hold. The clock started before the chooser call and ran through host acceptance. It includes preparation and the worker round trip. Session setup, failed attempts, and the separate PrBoom+ audit are outside the figures in the table.

A separate CPU Fire diagnostic from A764 matched PrBoom+ through shotgun discharge at tic 768. The prepared exit-room and A764 Fire diagnostics have separate receipts. [Audit summary](../evidence/stock-hardware/e1m4-colab.json)

## Prompt comparisons

Two bounded tests branched from the same sealed Route A head at tic 716. Each policy had 24 simulated tics. PrBoom+ replay verified the baseline, the guide with recent accepted outcomes, and the chooser that recorded a visual landmark and intent.

| Policy | Decisions | Net displacement (map units) | New cells | New sectors |
| --- | ---: | ---: | ---: | ---: |
| Action-only baseline | 11 | 0.02586 | 0 | 0 |
| Guide and recent outcomes | 9 | 0.02586 | 0 | 0 |
| Landmark and intent | 24 | 0 | 0 | 0 |

The landmark chooser selected Use 16 times and a small turn eight times. The production routes kept the action-only policy after both tests. [Audit summary](../evidence/stock-hardware/e1m4-colab.json)

## Opening fixture

The public Linux fixture uses pinned startup and turn packets with the exact gameplay GGUFs, a shared language companion, the pinned upstream vision model and projector, and stock Prism b12128. It runs the normal-spawn startup and separately makes a live decision between Turn Left and Turn Right from the saved startup checkpoint. The original L4 trial chose Turn Right at tic 2 and matched 334 ordered thinkers, all 4,000 indexed pixels, and all 4,053 ordered writes against PrBoom+. The alternate Turn Left packet has a CPU reference. The fixture checks outputs against supplied references. The extended route host tooling and tapes are outside this fixture. [Replay instructions](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/README.md) · [Fixture manifest](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/manifest.json) · [Route-worker inventory](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/main/repro/route-workers.json)
