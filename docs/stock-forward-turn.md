# Forward then turn on stock Prism

The branch starts at the accepted stock frame 1020 cut. Tic 1021 consumes `32000000` at DEMO1 offset 4093. Tic 1022 consumes `00000500` at offset 4097. A stock launch must derive the second input state from the verified physical publication of tic 1021. The CPU fixture for 1022 exercises the same world transition on CPU.

Target runtime is Prism b12128 at revision `d7b28968306207fd176e7ff10796ccb6be607865`. The hardware acceptance uses the GTX 1080 and the Bonsai 2 4B base SHA recorded by the launcher. Frame 1020 is the stock anchor. The inputs and candidate outputs for 1021 and 1022 below are CPU research evidence.

## Reproduce on CPU

Use Python 3.11 with NumPy and the existing Step 4B research tree. Set `$study` to the directory that contains `renderer` and `freeplay-cpu` under `frame1000-stock-render/step4b`. The builders also use the pinned WAD and PrBoom+ source from that tree. This checkout ships the builder and anchor files. A portable copy of the underlying research modules and source pins is still needed for an independent full build.

```powershell
$buildRoot = Join-Path $env:TEMP 'qwen-it-run-doom-forward-turn'
python -B -m runtime.build_route --study $study --output $buildRoot
python -B verify_evidence.py
python -B -m unittest discover -s tests
```

Use a fresh output directory. The CPU launcher runs the projection, distance and scale, plane, and draw modules in separate Python processes to isolate the research imports. It writes `launch-plan.json` after verification. The geometry and plane outputs include sparse FFN rows, packet ABI, typed input records, and CPU results. The projection output includes its WAD program and CPU screen bank.

Run `python -B -m runtime.stock_launcher` to inspect the preflight independently. The optional `--build` argument pins a geometry manifest by hash as a reference.

## Stage checks

| Check | Tic 1021 forward | Tic 1022 turn |
| --- | ---: | ---: |
| Exact slope and BAM points | 290 | 229 |
| Exact screen windows | 358 | 287 |
| Distance and along-offset segment packets | 158 | 135 |
| Joined scale cells | 846 | 860 |
| Exact opaque wall draws | 109 | 116 |
| Exact floor, ceiling, and sky draws | 179 | 193 |
| Complete native draw stream | 443 | 442 |
| Native pixel destinations | 4,000 | 4,000 |

The turn crosses a fixed-point camera top-byte boundary. The projection build carries that byte in the circuit and rejects a stale byte. Its shared slope and screen circuits fit in 9,116 of the 9,216 stock FFN rows. The actor rotation stage uses the same shift for the camera and actors to keep the relative operands inside the original stock guard. The two geometry builds feed CPU distance packets into the scale circuit. Cells outside the fast reciprocal proof use restoring division and one corrupted scale packet must fail the source check. The wider ray circuit covers the turn's outlying plane ray and rejects an invalid gap, screen row, and yaw.

The composition evaluates the recurrent wall clip, texture, reciprocal, screen, and world drawing circuits, consumes the generated plane descriptors, and samples the combined stream on CPU. The phase-only wall evaluator failed the terminal tile check. Running the full FFN rows through the terminal passed in both accumulation orders. Host code still supplies the ordered BSP fragments, plane sweep, and clipping snapshots used by the world overlays. The recurrent wall circuit checks its clip updates against the source fragments before emitting walls.

The verifier compares draw parameters and per-destination store order with the PrBoom+ trace. Native column flushes can interleave writes to different pixels. Position counts in the CPU manifests describe individual stage routes and include seeds when charged. The end-to-end target is 17,000 positions and one minute per frame. The older 20,000-position and 90-second acceptance window is recorded separately in the stock evidence.

## Physical launch gate

The preflight anchors to the accepted stock frame 1020 proof, its native comparison, indexed frame, and carry hash. It reports `launch_ready: false`. Tic 1022 has no physical parent until the forward frame passes independent acceptance.

Remaining work includes exporting and binding the player, ticker, and render workers to the exact stock runtime, retaining the physical publication and visible history, and verifying language state and logits with matched text history. The CPU composition still uses host BSP and Visplane work for some ingress. Verify the complete hardware trace, 4,000 indexed bytes, GPU memory, and end-to-end time before making a stock gameplay claim.

[Combined draw receipt](../evidence/stock-cpu/draws.json) · [Geometry receipt](../evidence/stock-cpu/geometry.json) · [Projection receipt](../evidence/stock-cpu/projection.json) · [Plane receipt](../evidence/stock-cpu/planes.json)
