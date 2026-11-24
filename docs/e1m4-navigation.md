# E1M4 forward and backward navigation

The navigation packet starts from the same physically accepted tic 1020 for both choices. Forward sends `32000000` and Backward sends `ce000000` at tic 1021. Turn sends `00000500` at tic 1022 from the accepted carry and displayed frame of the chosen branch.

The branches have separate player, ticker, and renderer bindings. They share the existing stock Bonsai language shard and use the fused BSP and clip transport. The turn reopens and verifies its own accepted journal, physical predecessor, native comparison, and language snapshot. A failed attempt keeps the last accepted head.

The CPU and GTX 1080 comparisons cover typed game state, camera and cursor, line stamps, thinker and RNG order, ordered draw operands, writes to each destination, and all 4,000 indexed bytes. The inactive respawn queue is present in the native trace and outside the compared stock state. The Backward position ledger includes the extra positions used to seed the wider reciprocal ROM in the exported stock renderer.

| Route | Tic 1021 | Tic 1022 |
| --- | ---: | ---: |
| Forward → Turn | 12,786 positions · 77.64 s | 11,970 positions · 76.59 s |
| Backward → Turn | 12,713 positions · 76.65 s | 12,077 positions · 74.90 s |

The isolated Odysseus fork handler ran all four live workers, rejected a stale sibling head, and reset both branches to the same anchor. The times cover command release through indexed publication. [GTX 1080 receipt](../evidence/stock-hardware/e1m4-navigation.json)

## Make and check the CPU bundle

Run these commands from the project checkout. The Step 4B study, physical archive, and exports are local paths. The acceptance reports bind CPU game and render evidence to independent PrBoom+ traces. Forward reuses the already qualified stock build.

```powershell
python -B -m runtime.navigation_sim --study $study --archive $archive `
    --output $simulation --export-ticker $backwardExports
foreach ($tic in 1021, 1022) {
    python -B -m runtime.interactive_player --study $study --live $archive --branch backward `
        --frame $tic --export (Join-Path $backwardExports "$tic/player")
}
python -B -m runtime.navigation_render --study $study --archive $archive build --cpu $simulation $renderer
python -B -m runtime.navigation_render --study $study --archive $archive export --cpu $renderer $backwardExports
python -B -m runtime.navigation_qualification --study $study --simulation $simulation `
    --renderer $renderer --exports $backwardExports --output $backwardReceipt
```

```powershell
python -B -m runtime.navigation_worker --make-anchor $anchor
python -B -m runtime.navigation_worker --prepare --study $study --archive $archive `
    --forward $forwardExports --backward $backwardExports `
    --forward-receipt $forwardReceipt --backward-receipt $backwardReceipt --bundle $bundle
python -B -m runtime.navigation_worker --check --bundle $bundle
```

These actions check pinned inputs, the carried text snapshot, model metadata, and the position ledger on CPU. They never start a stock inference worker. When the GTX 1080 is available, use the prepared anchor and bundle in the local Odysseus process.

```powershell
$env:ODYSSEUS_DOOM_NAVIGATION_BUNDLE = $bundle
$env:ODYSSEUS_DOOM_FORK_ANCHOR = $anchor
$env:ODYSSEUS_DOOM_FORK_WORKER = (Resolve-Path 'runtime/navigation_worker.py').Path
```

Keep the existing Qwenputer enable flag and stock worker interpreter. The **Live fork** tab displays the active anchor. Start each branch from 1020 and click **Turn** after its first accepted result. The stock worker enforces 17,000 positions and 90 seconds from command release to indexed publication, then compares the result with PrBoom+ before moving the dashboard to it.

## Collision reference

The next navigation fixture steers toward E1M4 line 354, attempts a floor rise of 64 map units, and walks back from the obstruction. The native reference records the rejected full move, the slide components, and the retreat. This fixture supplies the oracle for the next player circuit.
