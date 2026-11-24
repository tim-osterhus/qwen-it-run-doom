# Odysseus live E1M4 fork

The local Odysseus **Qwenputer → DOOM → Live fork** panel starts from the accepted stock frame 1012. It submits one short-tic command at a time to the stock worker.

| Choice | Physical command bytes for tic 1013 | Follow-up at tic 1014 |
| --- | --- | --- |
| Forward | `32000100` | Continue sends `32000100` from the forward carry |
| Lower thrust | `31000100` | Continue sends `32000100` from the lower-thrust carry |

The live worker runs the player, ticker, renderer and sampler on Bonsai 2 4B with stock Prism b12128. It checks the F16 command publication, game state, thinker and RNG order, native draws, each destination's indexed store order, and all 4,000 pixels against the matching pinned PrBoom+ trace. It verifies the matched-history Bonsai language controls. Odysseus keeps the previous accepted image visible while a job runs. The worker returns a new head after it passes native comparison and the 17,000-position and 90-second limits. Retry keeps the same input state. Restart returns to frame 1012 so the other option can run from the same anchor.

The frame timer starts at stock command release and ends at indexed publication. The dashboard also waits for immutable setup and the native and language comparisons. The pre-recorded view remains available separately.

## Hardware verification

Four fresh authenticated Odysseus jobs ran on the GTX 1080. Both branches started from the same accepted state hash. Each Continue job used its own new 1013 carry and sampler text state. The two paths differed at 27 pixels in frame 1013 and 88 pixels in frame 1014. The browser canvas matched the palette-expanded final publication, and a stale head submission was rejected without advancing the accepted frame. [Hardware receipt](../evidence/stock-hardware/odysseus-live-fork.json)

| Branch | Frame 1013 | Frame 1014 |
| --- | ---: | ---: |
| Forward | 83.38 s, 13,352 positions | 84.18 s, 13,625 positions |
| Lower thrust | 83.09 s, 13,352 positions | 84.03 s, 13,626 positions |

The four jobs took 147–162 seconds from creating the worker request to native acceptance. An earlier attempt ran out of Windows commit during preflight with 11 renderer holders. A serial retry published in 93.51 seconds and was rejected. The accepted schedule holds four renderer workers, fuses BSP dispatch and clipping into one guest context, and pipelines CPU-only preparation between GPU stages.

## Prepare the local worker

Use the Step 4B study and archive in the local Bonsai workspace. Prepare a private prefix directory on the same volume as the archive so existing files can be hard-linked. If the archive retired the text cache, this step uses the original Bonsai checkpoint on the stock GPU to restore the exact bytes. The GPU must be available for this step.

```powershell
$work = Join-Path $env:USERPROFILE '.codex/odysseus-doom-fork-runtime'
New-Item -ItemType Directory -Path $work | Out-Null
python -B -m runtime.live_fork --prepare-fixture (Join-Path $work 'fixture')
python -B -m runtime.live_fork --evidence (Join-Path $work 'fixture') --make-anchor (Join-Path $work 'accepted-anchor.json')
python -B -m runtime.live_fork --export-clips (Join-Path $work 'fused-models')
```

The fork reuses the [4,096-position stock feedback transport](stock-forward-turn.md#fused-bsp-and-clip-build). If needed, build it with `runtime.clip_feedback_transport` and set `DOOM_FORK_CLIP_TRANSPORT` to the executable. The fork exports one fused BSP and clip checkpoint for each of the two tiles and shares the existing Bonsai language shard. The renderer admits four prepared workers at a time and serializes GPU stages.

Configure the local Odysseus process with the following environment variables before launching it. Use the normal Odysseus sign-in.

```powershell
$env:ODYSSEUS_QWENPUTER_ENABLED = '1'
$env:ODYSSEUS_DOOM_FORK_WORKER = (Resolve-Path 'runtime/live_fork.py').Path
$env:ODYSSEUS_DOOM_FORK_PYTHON = (Get-Command python).Source
$env:ODYSSEUS_DOOM_FORK_ANCHOR = Join-Path $work 'accepted-anchor.json'
$env:DOOM_FORK_EVIDENCE = Join-Path $work 'fixture'
```

The worker interpreter needs the existing stock toolchain's Python packages, including NumPy and psutil. `DOOM_FORK_RENDER_MODELS` can point to the fused model directory explicitly. `ODYSSEUS_DOOM_FORK_OUTPUT` can point to the directory for local physical receipts.

The worker accepts only the two qualified branches shown above. The browser sends a command ID and current head ID. The server chooses the local inputs, assigns the job folder, rejects stale heads, and checks that the result binds the job, command, and parent carry before displaying it.
