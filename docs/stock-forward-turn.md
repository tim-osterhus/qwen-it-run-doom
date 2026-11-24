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

Use a fresh output directory. Add `--replay-tics` to rerun both CPU player and thinker transitions from the archived 1020 carry and check all four pre- and post-tic cuts. The build runs projection, geometry, topology, planes, and framebuffer composition in separate CPU processes. It writes `launch-plan.json` with the topology, plane, and draw evidence hashes after verification. The stage directories retain sparse FFN rows, packet ABIs, and CPU outputs. The topology packet binds the WAD program and the CPU screen and scale banks to the admitted command and post-tic state.

Run `python -B -m runtime.stock_launcher` to inspect the preflight independently. The optional `--build` argument pins a geometry manifest by hash as a reference.

## Stage checks

| Check | Tic 1021 forward | Tic 1022 turn |
| --- | ---: | ---: |
| Exact slope and BAM points | 290 | 229 |
| Exact screen windows | 358 | 287 |
| Distance and along-offset segment packets | 158 | 135 |
| Joined scale cells | 846 | 860 |
| BSP leaf arrivals | 45 | 48 |
| Native wall fragments in order | 55 | 53 |
| Native clip columns in order | 256 | 256 |
| Recurrent clip tiles | 81 | 78 |
| BSP and clip positions | 2,139 | 2,044 |
| Exact opaque wall draws | 109 | 116 |
| Exact floor, ceiling, and sky draws | 179 | 193 |
| Directory, sweep, ray, and plane writer positions | 2,128 | 2,271 |
| Exact world overlay draws | 95 | 73 |
| Complete native draw stream | 443 | 442 |
| Native pixel destinations | 4,000 | 4,000 |
| CPU renderer route positions, including published seed charges | 10,844 | 10,451 |

The turn crosses a fixed-point camera top-byte boundary. The projection build carries that byte in the circuit and rejects a stale byte. Its shared slope and screen circuits fit in 9,116 of the 9,216 stock FFN rows. The actor rotation stage uses the same shift for the camera and actors to keep the relative operands inside the original stock guard. The two geometry builds feed CPU distance packets into the scale circuit. Cells outside the fast reciprocal proof use restoring division and one corrupted scale packet must fail the source check. The wider ray circuit covers the turn's outlying plane ray and rejects an invalid gap, screen row, and yaw.

The BSP dispatcher consumes the PC-indexed screen bank and submits ordered wall fragments to the recurrent clip circuit. Its next window decision reads the returned solid-column occupancy. The same clip terminals supply wall texture bounds, the plane directory and sweep, and the overlay silhouette pass. Leaf visibility feeds the directory in dispatch order. The plane writer receives the sweep's spans and sky columns, and the sampler consumes the composed draw stream. The CPU build uses host transport for the typed circuit packets and WAD data, with exact source and native comparisons serving as checks.

The branch controls perturb one value at a time. A stale solid-column reply changes the next BSP fragment. Raising one floor mark at column 79 shortens one sweep command on each tic. Lowering one recurrent overlay clip edge shortens the masked wall draw at framebuffer address 2141 on the forward tic and 2228 on the turn. Both edge controls preserve the number of draws.

The verifier compares draw parameters and per-destination store order with the PrBoom+ trace. Native column flushes can interleave writes to different pixels. The CPU renderer totals sum the projection, geometry, topology, wall, plane, overlay, screen, and sampler routes, counting recurrent clipping once. They exclude simulation and hardware runtime overhead. The end-to-end target is at most 17,000 positions and 90 seconds per frame. The journal's extended diagnostic ceiling is 20,000 positions and 90 seconds per frame.

## Physical launch gate

The CPU preflight anchors to the accepted stock frame 1020 proof, its native comparison, indexed frame, and carry hash. Each session derives tic 1022's parent from the forward frame after independent physical acceptance.

The stock session launcher reuses the research SQLite journal and independent PrBoom+ comparator. To open a new route journal, run `python -B -m runtime.stock_session --study $study --database $database open`. Once a physical worker plan is available, `issue $workerPlan --artifact $commandFile` releases the next command once and writes the exact command artifact for that attempt. The launcher verifies the pinned player, ticker, and renderer JSON manifests before release. The plan also binds stock b12128, the base checkpoint identity, the accepted prestate, and that tic's command. The worker reads the artifact through `bind_worker_command` and returns the plan and artifact alongside its raw stock publication.

Run `accept $runDirectory $acceptanceOutput` with the same journal after the worker returns. Acceptance checks the exact attempt, command, cursor, worker identities, and complete prior display history. It links the retained BSP, clip, plane, and silhouette publications to the sampler input and compares the player and sampler language handoffs with matched-history base controls. It then compares the publication against the pinned PrBoom+ trace and derives the next ingress from the stock artifacts. It enforces both ceilings of 20,000 positions and 90 seconds per frame. A rejected attempt keeps the previous accepted state. Run `fail $id $attempt` and then `issue` with a fresh command artifact path to get a new ticket.

The interactive supervisor binds one player, ticker, and renderer manifest per tic under the study's model-storage directory. The component adapters export stock split checkpoints on CPU and share the language shard. `check` verifies the manifest bindings and the archived display history on CPU. The supervisor derives the turn's plan from the accepted physical forward carry.

```powershell
$exports = Join-Path $env:USERPROFILE '.codex/qwenpu-step4b-evidence/model-storage/forward-turn-stock-b12128'
python -B -m runtime.interactive_run --study $study --archive $archive --exports $exports --workspace $run check
python -B -m runtime.interactive_run --study $study --archive $archive --exports $exports --workspace $run run
```

Set `$archive` to the parent of `frame-1020-integrated-reciprocal` and `$run` to a directory for the journal and physical receipts. The `run` action starts the stopwatch after the workers report READY and before the journal releases each command. It checks 17,000 positions and 90 seconds before advancing the route. A timing study can use `--measure-through-ceiling` in a separate workspace to collect both exact frames within the journal's diagnostic ceiling. The supervisor reports a target failure if either frame exceeds the target. A resumed turn automatically locates its journaled forward run or takes `--prior-run` pointing to that publication.

## Measured stock run

Both physical frames passed PrBoom+ comparison and the matched-history player and sampler controls on the GTX 1080. The forward frame published in 84.437 seconds at 12,786 positions. The turn consumed its journaled carry and published in 88.255 seconds at 11,970 positions. Both of these historical measurements meet the current target. [Physical receipt](../evidence/stock-hardware/forward-turn.json)

The measured run used `--compact-producers --projection-two-load $projectionManifest --measure-through-ceiling`. Set `$projectionManifest` to `projection-two-load/projection.json` under `$exports`. BSP dispatch and recurrent clipping use the pinned 2,048-position feedback transport. The slope and atan stages share one model opening, and screen projection uses the second. Wall and plane workers overlap once the earlier roles have released their contexts.

A separate trial limited resident Python workers to four, overlapped projection with scale, and preloaded the ticker. That forward frame independently passed at 72.318 seconds and 12,786 positions. Turn attempts from its accepted carry hit recurrent clip context allocation failures. The retry reached 51.454 GB of sampled Windows commit against a 51.459 GB limit.

## Fused BSP and clip build

The fused circuit preserves the clip register addresses and places BSP dispatch in separate lanes of the same checkpoint. It merges the dispatcher's 80 identical initialization gates into a single row with 80 outputs. The resulting checkpoints use 9,194 and 9,014 of 9,216 FFN rows. The stock feedback harness uses one 4,096-position guest context for both producers, retains the clip terminals in that context, and records the dispatcher and clip charges separately. `--lean-workers` verifies the sampler checkpoint before releasing the command. CPU preparation for the wall worker overlaps the fused clip stage, and its GPU work starts after that context closes.

Set `$cpu` to the forward-turn CPU qualification directory. Pick a fresh `$exports` subdirectory for `clip-context-4096` and fresh `clip-fused` model paths. `$original` and `$shared` are the original Bonsai GGUF and the shared language shard already bound by the renderer tile.

```powershell
python -B -m runtime.clip_feedback_transport build (Join-Path $exports 'clip-context-4096') --study $study
foreach ($tic in 1021, 1022) {
    python -B -m runtime.clip_fusion --study $study qualify $cpu $tic
    $program = Join-Path $cpu "projection/$tic/wad-program.bin"
    $model = Join-Path $exports "$tic/clip-fused/core-fused.temporary.gguf"
    New-Item -ItemType Directory -Path (Split-Path $model) | Out-Null
    python -B -m runtime.clip_fusion --study $study export $program $model --original $original --shared $shared
}
$projectionManifest = Join-Path $exports 'projection-two-load/projection.json'
python -B -m runtime.interactive_run --study $study --archive $archive --exports $exports --workspace $run `
    --lean-workers --fused-clip --projection-two-load $projectionManifest run
```

The GTX 1080 published the forward frame in 75.75 seconds at 12,786 positions and the turn in 83.39 seconds at 11,970 positions. The turn used the journal's accepted forward carry. Both matched PrBoom+ for the checked game state, RNG order, draw requests, store order, and all 4,000 indexed pixels. The retained F16 clip operands and Bonsai language controls also matched. The fused clip stage used 2,139 and 2,044 positions, respectively. [Fused hardware receipt](../evidence/stock-hardware/fused-clip.json)

The forward used `--prewarm-ticker --parallel-render`. On turn retries, overlapping GPU startup exhausted Windows commit during projection and scale or during player startup with the ticker resident. The accepted turn used the command above with only CPU wall preparation overlapping the fused clip stage. The turn's clip stage peaked at 47.05 GB of sampled system commit.

[Combined draw receipt](../evidence/stock-cpu/draws.json) · [Geometry receipt](../evidence/stock-cpu/geometry.json) · [Projection receipt](../evidence/stock-cpu/projection.json) · [BSP and clip receipt](../evidence/stock-cpu/topology.json) · [Plane receipt](../evidence/stock-cpu/planes.json) · [Overlay controls](../evidence/stock-cpu/overlay-controls.json)
