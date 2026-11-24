# E1M4 combat and free-play qualification

Milestone 3 requires a continuing player-controlled route from an accepted stock frame. The model must carry game state through opening a door, removing a collected item, and fighting an enemy. The native comparison covers ordered thinker and RNG events and the 80×50 indexed framebuffer. The target is 17,000 positions and 90 seconds per frame on stock Prism b12128 and the GTX 1080.

## Native route from tic 1020

The reference preserves the original first 1,020 commands and plays 128 new commands in one PrBoom+ process. The `Use` command at display 1072 opens door 1832 in sector 263. The player picks up armor and two health bonuses at displays 1106, 1111, and 1115. The `Attack` command at display 1140 discharges on display 1143 and takes imp 29 from 60 HP to −5 in seven hits. Native leveltime is one lower than the display number.

Clearing the use byte alone removes door activation. Clearing the attack byte alone removes player-sourced damage and the attack's sound alert. Each clears one command and preserves the earlier input stream. Paired native runs with state tracing on and off matched every indexed pixel of all 129 displays, including the anchor. A continuous capture checked 128 adjacent thinker chains. [Native commands and reference](../evidence/stock-cpu/e1m4-combat-native.json)

## Model integration

The 197-row shotgun circuit accepts the live attack bit and publishes the weapon timer, flash, ammo, extra light, and requested sound or discharge work in four positions per invocation. Sixteen isolated GTX 1080 packets matched the expected F16 bytes, including the imp route's stationary start and flash decay. The no-attack control stayed in the ready state. The probe carries weapon fields across invocations and takes actor state from the scoped fixture. Parked text, KV and recurrent state, logits, and the next token matched the untouched Bonsai checkpoint.

The stock sound portal circuit reads live floor and ceiling heights and decides whether sound crosses each portal. With the host scheduling depth-first visits, the GTX 1080 matched all 114 native visits in order at 420 positions. Opening sector 263 added a visit at a cost of three positions. The assisted traversal leaves stack and visited-state management with the host.

The active manual-door circuit uses 32 FFN rows and four positions per update. CPU qualification carried its own ceiling, direction, and timer through 844 native steps across three activations. Nine isolated GTX 1080 packets matched the F16 reference for opening, waiting, closing, retirement, and an inactive control. The circuit begins at the door thinker with a live sector height and an unobstructed plane.

The full route still needs model-produced swept movement, ordered world mutations and combat requests, and renderer inputs from the accepted world. A pickup must unlink its actor and update the item-respawn queue even in this single-player fixture. A discharge must apply RNG and damage in order, publish the new blood or puff actors with stable IDs, and supply flash lighting, ammo, and face updates to the renderer. A host command can schedule guest-produced requests and marshal changed records. Native outputs enter the comparison after the candidate has published each frame.

The combined CPU trial starts from the accepted frame 1020 and compares no attack, attack, and turn-and-attack at display 1021. All three match the checked typed world, thinker and RNG order, and all 4,000 indexed pixels. The no-attack capture also contains native draw and store records and matched those in order. This trial uses CPU sound scheduling and source-based draw generation with the stock-layout sampler. A combined stock execution still needs the player, ticker, and renderer to consume the prior stages' device output under the frame budget. [Stage receipts](../evidence/stock-hardware/e1m4-combat-stages.json)

## First discharge from two carried branches

The straight and turn-and-attack commands share the accepted display 1020 state. Three coast commands advance the emitted state of each branch to display 1024. Straight hits linedef 319 seven times. Turn-and-attack hits barrel 193 twice, moves it from 20 to −5 HP, and then hits walls five times. Each branch consumes one shell and publishes seven linked puff actors. The full world comparator checks 336 thinker dispatches per branch and maps newly allocated actor IDs to the native observer's IDs by dispatch order.

One stock hitscan checkpoint computed both branches' sequential RNG, hit admission, damage, impact coordinates, and puff operands. It used 1,536 positions in 4.53 seconds for straight and 1,296 positions in 3.81 seconds for turn-and-attack. Both branches then used the same physical 302-position player movement checkpoint. The verifier compares exact compatibility RNG requests, indices, and returned bytes. It checks raw seed recurrence within each run because PrBoom+ initializes shadow seeds from process time.

The host prepares the ray intersections and their order, publishes record links, executes the current thinker callbacks, and generates the draw requests. A shared stock sampler matched all 4,000 native indexed bytes on each of the eight frames. The turned discharge used two device palette passes to resolve dependent translucent puff stores. [Device and native receipts](../evidence/stock-hardware/e1m4-first-discharge.json)

Those palette passes brought the turned discharge's sampler stage to 2,206 positions and 50.87 seconds. A separate replay of its retained stock stores used one warm palette worker for the same eight lookups. The worker used 24 positions and took 0.10 seconds after loading. Both produced the same final indexed bytes.

The contiguous shared camera range pushed the linked actor projection to 10,335 FFN rows. A sparse selector over the two source-derived yaw values passed the actor tests at 8,997 rows. Three visited BSP partitions change sides during the coast. The earlier slope report listed a fixture maximum of 559,104. The stock slope circuit covers the actual eight poses, including the maximum denominator of 616,879.

## Stock continuation through discharge

Both branches' weapon phases matched the native callback order at four positions per tic. Physical movement used 302 positions per tic. The stock windup ticker consumed the physical movement cuts at displays 1021–1023 and published the world and ordered callback and RNG journals. Its 844 retained packets matched across 5,502 positions. The two emitted display 1023 states regenerate the exact discharge ingresses. One terminal ticker checkpoint then matched the display 1024 world, both sets of 336 thinker dispatches, and all 60 and 62 RNG draws across another 808 positions.

The stock BSP selector uses the live camera to choose sides and box stations. The recurrent dispatcher and clip worker matched 445 ordered wall ranges and 2,095 clip columns across the eight frames. The pair used 2,185–2,580 positions and took 6.41–7.53 seconds per case after both workers loaded. Scalar screen windows and endpoint scales supply those workers. The separate GTX 1080 slope test matched every quotient and octant byte in the eight pinned WAD point banks.

In the CPU replay, swapping one neighboring side value at the same camera changed the visited PCs. Swapping a box station changed the selected projection corners. The visible ranges stayed the same for those controls. Stock dispatch leaves supplied the physical actor projection on display 1024. It produced 37 straight and 56 turned visible actors in 716 and 883 positions. Source-based draw generation from each physical display 1024 poststate reproduced the exact indexed image, draw packets, and ordered stores already checked by the sampler.

The turned frame's raw and composited images have different hashes. The text rebind rebuilt Bonsai history with the composited hash and matched an untouched Bonsai run, including the restored KV and recurrent state and subsequent decoding. This isolated repair and control took 54.38 seconds. A separate stock sampler probe restored the composited history at display 1025 and matched the untouched text control. That probe used a diagnostic draw stream. Gameplay after discharge remains open.

The discharge still calls host ray intersection and actor movement and AI routines. The renderer needs a live connection from its projection, planes, texture, and overlay producers to the sampler. The integrated command-release clock and position ledger remain open, so the individual stage measurements do not establish the 17,000-position and 90-second target. [Continuation receipts](../evidence/stock-hardware/e1m4-discharge-continuation.json)

The door, pickup, and enemy route starts separately from the accepted display 1020 anchor. Crossing line 307 on display 1102 activates sector 33's lift. On display 1106, the lift's height check collects armor after that actor has dispatched, and the pending thinker retires on display 1107. The current stock anchor omits the six historical respawn queue records. A continuing route needs their provenance, lift-driven contact, queue updates, and ordered deferred removal. [Native command sequence](../evidence/stock-cpu/e1m4-combat-native.json)

## Discharge draw producers and release budget

Both display 1024 stock ray runs matched every candidate segment in order, including all 160 crossings. Physical determinant and signed quotient packets determine the fractions. A fresh stock hitscan run consumed those packets and matched the typed cuts and journals. The host supplies the blockmap walk, stamp writes, ordering, and slope operands. The expanded physical ticker now computes puff height integration, idle Look policy, and the ordered Chase RNG draws. Sight, collision, and remaining actor effects still run through host callbacks.

Physical screen projection and retained endpoint scales feed the recurrent BSP and clip. The stock wall distance and scale workers matched all 194 used native endpoints. The stock wall, plane, world overlay, and screen producers emit draw descriptors for both branches. Demand seeding reduced wall charges to 1,193 straight and 1,234 turned by loading 73 and 74 reciprocal pages.

Fresh stock sampling of the retained draw streams matched the full indexed image and per-destination write order. The straight frame matched 5,103 writes and the turned frame matched 4,986, including eight dependent palette writes. The timed draw-packet release through indexed publication took 41.82 and 59.33 seconds, including diagnostic controls. The stock text append from the prior snapshot reproduced the turned composited handoff in 5.74 seconds.

The measured stage positions sum to 14,776 straight and 16,637 turned. These are separate invocations. The remaining host operations and the requirement for one sustained command-release clock leave the 17,000-position and 90-second whole-frame gate open. [Stock producer receipts](../evidence/stock-hardware/e1m4-discharge-stock-producers.json)

## Linked weapon and discharge checkpoint

Both display 1024 discharges run through one stock Bonsai 2 4B checkpoint. It advances the shotgun psprites, charges one shell, selects the DDA cells, computes ray determinants and fixed-point fractions, orders intercepts stably, and computes the pellet hits, damage, and puff operands. The shared graph fits in 8,612 of 9,216 FFN rows. Combining adjacent prefix rows in the DDA preserves the block cell sequence and frees 768 rows. The turned shot reuses 18 determinant packets and one division packet with exact matching operands within that shot, saving 273 positions. Every pellet still advances its ordered RNG and publishes its own effects.

The fresh cut and weapon terminal feed the stock ticker, which includes the sight and collision packets and barrel motion. The ticker matches 336 thinker dispatches on each branch. Its emitted world binds the retained draw streams, and a fresh stock sampler reproduces the native 80×50 image through text publication. The turned history names the final composited image and matches the untouched Bonsai control. The stage ledger includes both text appends used by that path. [Linked hardware evidence](../evidence/stock-hardware/e1m4-discharge-linked.json)

| Branch | Discharge positions | Discharge after load | Retained draw release to publication | Sum of measured stage positions |
| --- | ---: | ---: | ---: | ---: |
| Straight | 3,037 | 6.17 s | 9.32 s | 15,166 |
| Turned | 3,275 | 5.29 s | 21.45 s | 16,828 |

The turned subtotal leaves 172 positions for remaining work. Straight hit linedef 319 seven times. Turned dealt 15 then 10 damage to barrel 193 and hit walls five times. Both branches charged one shell, linked seven puffs, and matched all 4,000 pixels. The movement journal also matches the order and results of all 21 native collision trials.

The launcher takes the existing local research tree and retained fixture paths. Use the pinned PrBoom+ observer directories under `$native` for the discharge and native ticker comparison. Use the detailed traces in the continuation directory for pixel and movement-journal comparisons.

```powershell
$shotArgs = @('--study', $study, '--carry', $carry, '--native-root', $native)
python -B -m runtime.combat_linked_shot_stock @shotArgs --output $cpu
python -B -m runtime.combat_linked_shot_stock @shotArgs --physical-from $cpu --output $shots

python -B -m runtime.combat_discharge_ticker_stock run --study $study --archive $archive `
  --carry $carry --inputs $prior --native-root $native --linked-shots $shots `
  --prior-ticker-chain "$continuation/ticker-chain" --stock-sight --stock-collision --output $ticker

python -B -m runtime.combat_publish_stock --study $study --archive $archive `
  --prior-sampler "$prior/sampler-eight" --continuation $continuation --wall "$continuation/wall-stock-1024-demand-v1" `
  --ticker-source $ticker --output $publication
```

The host supplies map and actor candidate reads, line stamping and relinking, sight traversal inputs, and some actor callbacks. Physical draw producers still run separately from this link. Full acceptance requires live draw generation after the command and one clock through publication on the GTX 1080.

## Command release through indexed publication

`runtime.combat_frame_release` starts its clock before reading the command bytes. Display 1024 consumes a coast command on both branches. The earlier Attack and Turn-and-attack commands select distinct physical display 1023 parents. The launcher binds each parent’s world, indexed frames, and Bonsai snapshots to its branch receipts.

The held movement and draw workers prepare their static models before the coast command. After release, the shortened discharge feeds the fresh stock player worker and the ordered ticker. The ticker publishes its world to the draw worker, which generates its own worklists, clip ranges, wall pages, planes, actors and overlays. The sampler consumes those new descriptors and publishes the final indexed image and ordered stores. The turned branch includes the stock palette lookups. The runner records the final Bonsai text timestamp separately.

The native comparison opens after indexed publication. It checks the final 4,000 bytes, per-address store order, typed world, RNG classes and returned bytes, and observed draw operands. The native logger records shape and blend flags for seven turned translucent draws. Their eight dependent writes and final pixels are checked. Stock workers consume fresh host-prepared ray and wall-scale operands. The host still traverses some geometry and actor candidates, stamps lines, computes fast-path wall reciprocals, and applies thinker links.

```powershell
python -B -m runtime.combat_frame_release --study $study --archive $archive --carry $carry `
  --windup "$continuation/ticker-chain" --prior-sampler "$prior/sampler-eight" `
  --resources $continuation --command $coastFile --branch yaw-attack --renderer stock `
  --stock-replan --short-hit --defer-language --parallel-layers --two-load-projection `
  --prewarm-start --prime-projection --single-text-handoff --output $release
```

The command file is four zero bytes. Use a fresh output for `--branch attack` to measure the straight predecessor. `--renderer host` is the separately scoped live source draw comparison. The release receipt reports actual charged positions and elapsed seconds and keeps the whole-frame stock qualification flag separate.

| Branch | Charged positions | Release to indexed publication | Release to final text |
| --- | ---: | ---: | ---: |
| Straight | 14,689 | 88.68 s | 92.29 s |
| Turned | 16,317 | 87.04 s | 94.92 s |

Both indexed results match all 4,000 pixels and the per-address order of the 5,103 straight and 4,986 turned stores. The measurement uses prepared models. The two parked startup workers and the screen projection prime all report zero gameplay positions before release. The short discharge saves 393 straight and 360 turned positions. The turned compositor keeps the raw image out of Bonsai’s visible history and appends the resolved hash once. [Command-release receipts](../evidence/stock-hardware/e1m4-command-release.json)

## Continuous route after queue recovery

The stock anchor omits both the six historical respawn entries and the initial shell count. The original DEMO1 prefix was independently replayed to derive these supplements. The pinned spawn records and removal journal recover the six queue entries, and the pinned command stream and weapon timings recover 10 shells and zero extra light.

The CPU route carries player, door, lift, pickup, and queue state from display 1020 through 1135. The armor remains linked through its pickup on display 1106, and it retires at its next dispatch on 1107. Suppressing the lift contact or retiring the thinker immediately fails the comparison.

A fresh PrBoom+ CPU run regenerated the surrounding world from the original command prefix and matched the accepted display 1020 cut. The independent comparison matched 129 displays through 1148, including indexed pixels, thinker order, and compatibility RNG. The two native processes initialized different raw RNG seeds. Their seed recurrences were verified independently, and the candidate journal rebases those advances onto the stock anchor seeds. Clearing the Use bit at display 1072 leaves the door closed and changes the projectile allocation from 334 to 333.

The CPU projectile path derives imp 29's launch at display 1136 from that source-engine actor state. It checks the first dispatch on the birth tic, links, ordered collision walks, and live RNG. At display 1144 the projectile applies 9 damage, armor absorbs 1, and player health falls from 67 to 59. At display 1148 the projectile reaches explosion state 100. The flight uses the same projectile carry and source-engine context for the surrounding thinkers. [CPU route evidence](../evidence/stock-hardware/e1m4-discharge-linked.json)

The original 2,048-position text context would overflow at display 1029 with the native route’s frame hashes. An expanded 12,288-position probe restored 173 labels through display 1172 exactly, including the next-token result, on the GTX 1080. Its active text position was 11,818. This probe used reference labels and checks the text transport’s capacity for the route.

## The imp’s defeat

The existing Attack input at display 1140 discharges at 1143. Seven pellets deal 65 damage, reducing imp 29 from 60 to −5 health before its airborne projectile hits the player at 1144. A fresh source trace extends the route with 24 neutral commands through display 1172. The imp reaches permanent corpse state 461 at display 1169. The CPU check carries the weapon, pellet RNG and damage, seven blood actors through retirement, and the imp’s collision and corpse transitions from their admitted source cuts.

Clearing the Attack bit leaves the imp alive at 60 health. Advancing the compatibility RNG cursor by one makes the lethal-cut comparison fail. These checks use source-produced surroundings outside the specific CPU carry slices. They establish the route to compare during stock continuation.

The route’s actual display 1021 command is `00001900`. Its physical player and ticker consume the accepted 1020 cut, use 302 and 1,072 positions respectively, and match the full typed PrBoom+ world. This includes imp 29’s first chase move and the compatibility draw at index 104 with byte 69. The `32000000` command at display 1022 consumes that physical ticker’s emitted world and charges 336 player and 677 ticker positions. Display 1023 continues from that output and charges 330 player and 781 ticker positions. It uses capped bob and an eight-aperture sight worker and matches all 151 ticker terminal packets. The three hardware checks end at ticker publication.

A source collision probe from the physical display 1023 output accepts the next move to map Y −465.984. The stock player’s certified movement corridor currently ends at Y −458.
