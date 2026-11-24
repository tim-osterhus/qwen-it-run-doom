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

A source collision probe from the physical display 1023 output accepts the next move to map Y −465.984 in subsector 579. The first stock 1024 worker handles the northern thing-cell walk on that trial. A one-fixed-unit test below Y −472 exposed a different walk. The next player worker checks that seam and selects the southern thing cells.

## Opening route publication

Display 1024 consumes the physical 1023 world and publishes its indexed frame in 18.62 seconds on the GTX 1080 with stock Prism b12128. The charge is 2,116 positions, including 330 for the player, 762 for the ticker, 1,019 for sampling, and five for the sampler’s initial text prompt. One monotonic clock covers the prepared command release, live player and ticker execution, host draw generation, and the stock sampler’s final indexed write. State checks include thinker and link order, scratch, status, and 11 RNG draws. The native respawn queue remains unchanged during this display and is absent from this stock carry.

PrBoom+ matches all 4,000 indexed bytes and the per-address sequence of all 4,540 stores. A control that changes one shade in the store log fails at the affected address. The renderer uses the emitted world to generate fresh descriptors on the host. The stock sampler publishes the indexed image from those descriptors. The measured run is indexed-only.

A separate verification sampled displays 1021–1024 from their physical ticker outputs and appended each actual image hash to the preceding stock text state. Position and logits matched an untouched Bonsai control after each frame. Those checks qualify the text carry through 1024 and use separate simulation and rendering clocks.

Display 1025 consumes the verified 1024 physical world and text carry. Its player, ticker, sampler, and text handoff charge 330, 670, 1,027, and 64 positions. It uses 2,091 positions in 19.16 seconds from release to indexed publication. PrBoom+ matches all 4,000 bytes and 4,544 per-address stores. The retained text snapshot matches an untouched Bonsai run. The player’s next clock wraps at leveltime 1024, and its radius-expanded thing walk drops the northern cells while preserving the map line walk. The ticker compares a negative sight bound using C truncation and runs the fallback chase direction sweep with live RNG and collision ports.

Display 1026 consumes the physical 1025 world and text. It uses 2,691 positions in 24.94 seconds and matches all 4,000 indexed bytes and 4,545 per-address stores. The device computes south-facing floor and sky ray and writer packets for 437 positions of that total. The host still schedules BSP traversal and span closure, and supplies wall and overlay draws. The previous text snapshot and the new logits match the untouched run.

Display 1027 keeps the stock plane path and uses 3,170 positions in 27.02 seconds. The stock sight worker consumes the ninth aperture and clips when the top slope crosses the bottom slope. The comparison matches all 4,000 indexed bytes, 4,541 per-address stores, 329 thinker dispatches, and 17 RNG draws from the carried display 1026 world. The stock text handoff also matches the untouched control.

Displays 1028 and 1029 use the same stock player and ticker shards with fresh per-display command and carry manifests. Display 1028 adds the southern thing-cell row and matches all 4,543 ordered stores in 28.60 seconds and 2,271 positions. Display 1029 crosses from subsector 579 into 580 and matches all 4,546 stores in 24.97 seconds and 2,806 positions. Both match all 4,000 indexed bytes. The 12,288-position wrapper restores the actual display 1027 text snapshot and matches the untouched control at both displays. The active text position reaches 2,056 at 1029.

The next checkpoint continues through displays 1030 and 1031 on a shared regional player and ticker export. It admits the new subsector and line-cell walk. Actor 38's collision with line 401 uses the same stock diagonal comparison with an exact 64-unit operand encoding. Display 1030 publishes in 27.27 seconds and 2,562 positions. Display 1031 publishes in 24.14 seconds and 2,518 positions. Both verify the full indexed image, ordered stores, typed carry, and restored text.

Display 1032 reuses the same physical player and ticker shards and relinks the player from block 638 to 590. Actor 101's sight succeeds, and its live reaction timer prevents the missile-range RNG request. That ordering matches PrBoom+. The full release takes 24.46 seconds and 2,545 positions.

The next named checkpoint publishes display 1033 in 25.07 seconds and 2,699 positions, then display 1034 in 24.23 seconds and 2,286 positions. The untouched Bonsai control restores the already verified predecessor snapshot and produces the same current snapshot bytes and handoff as the candidate. The independent control takes about six seconds on this checkpoint.

The expanded south corridor admits display 1035's move into subsector 568 and the next boundary at display 1036. Their complete releases take 24.71 seconds at 2,394 positions and 26.01 seconds at 2,746 positions. Actor 101 keeps chasing at display 1035. Its reaction timer reaches zero while its live movement counter remains positive.

On display 1037, actor 115 sees its sound target, consumes the see-sound RNG call, and enters its chase state in the same thinker dispatch. The stock ticker reproduces that order from display 1036's emitted state. The frame matches all native pixels and ordered stores in 25.96 seconds and 2,537 positions, with the carried text checked on untouched Bonsai.

Displays 1038 and 1039 use one player binding for the expanded thing scan. It preserves the native visit order for live item 56 and checks that its contact box is still outside the movement footprint before packing. Moving the item into overlap trips that guard. Both consecutive hardware releases match PrBoom+ and the untouched text control. They take 24.81 seconds at 2,070 positions and 26.44 seconds at 2,626 positions.

The next shared player graph carries displays 1040–1044. The player relinks from block 590 to 542, preserving item 56 as its next link. The thing visit order reverses at display 1042, and the same frame generates weapon X −37,632 with the signed origin codec. All five hardware releases match PrBoom+ and stay within the frame target.

The next region reuses the physical ticker shards from display 1040. At display 1046 the live view yields zero plane spans. The renderer publishes an empty plane list at zero plane positions, then samples the wall and overlay draws. Resuming from the accepted display 1045 output matches PrBoom+ in 23.21 seconds and 2,046 positions.

The same named checkpoint carries displays 1047–1049. Its final display matches PrBoom+ in 23.77 seconds and 1,941 positions. That checkpoint closes 26 consecutive measured releases from 1024 through 1049. Each compares the 4,000 indexed pixels and the ordered stores at each address against the native observer.

Display 1050 consumes the stock 1049 carry. The player prefix supplies live thrust, camera and weapon values. The slide worker uses a stock collision packet to publish the blocked trial, walks three corner rays with zero X block advances, and carries the accepted approach relink into the tangent trial. It selects linedef 1834 and publishes momentum (−8,066, 0) in fixed-point units. The linked release matches 60 ordered movement observations, 329 thinker dispatches, eight RNG calls, 4,000 indexed bytes and 4,472 per-address stores in 49.63 seconds at 1,886 positions.

Display 1051 consumes that accepted carry. It switches to unsaturated bob and the short-ray side predicate, selecting linedef 317 at fraction 21,135. The same slide checkpoint matches 59 ordered movement observations and both relinks. The frame matches all 4,000 indexed bytes and 4,510 per-address stores in 36.57 seconds at 2,351 positions.

The slide checkpoint combines stock ray determinants, fractions and ordering, collision masks, and final motion and friction. The live host walks the map and candidate lists, scales approach and tangent momentum, and applies the ordered relinks. Validation rejects stale or malformed blocked state and a skipped approach relink when a valid perturbed block chain makes its effects observable. Replaying 1050 from the retained hardware terminals reproduces its exact cut. Changing the final momentum byte changes the cut. Changing the endpoint byte fails the tangent check.

Display 1052 turns the live player 90 degrees. The east-facing ray and writer checkpoint consumes its live camera and publishes 127 plane descriptors in 643 positions. The complete turn matches all 4,000 indexed pixels and 4,544 per-address stores in 29.92 seconds at 2,614 positions. Display 1053 continues forward from that output and matches in 32.52 seconds at 3,124 positions.

Display 1054 encounters a sight slope whose whole quotient exceeds the divider's four octal digits. The host splits off a whole multiple of that window, passes the positive residual to the unchanged stock divider, and rejoins its exact result and clipping predicate. The full frame matches in 32.77 seconds at 3,039 positions. Reusing the east plane and ticker checkpoints carries the following forward frame in 53.57 seconds at 2,562 positions.

The next three releases cover the status-face change at 1056 and the larger thing-cell scan at 1057. The host checks the live position and radius of item 329 before packing the single-witness collision operands. Moving the item into overlap fails that admission. The three complete frames match PrBoom+ in 32.29, 37.95, and 56.79 seconds at 3,002, 3,146, and 2,527 positions.

Displays 1059–1066 reuse one signed player binding. Display 1062 moves the live player from block cell 494 to 495 and matches PrBoom+ in 33.86 seconds at 2,745 positions. The latched text snapshots stay pinned through all eight releases. Display 1064 had the longest release in this batch at 75.46 seconds.

The next four releases cover actor 101's chase-to-attack transition at 1068, the larger thing-cell scan, and the player's move into subsector 569 at 1070. The in-process resume runner reuses checked text snapshots while their file identity and event record stay the same. The first frame takes 64.31 seconds. The next three take 24.87, 24.30, and 25.37 seconds.

Display 1072 applies Use from the live 1071 pose before XY movement. A separate stock Use worker publishes four ray packets and takes 72 positions. Its typed cut appends door thinker 330 and sets the Use latch. The same tic dispatches the door after the preceding thinkers, raising sector 263 from 8 to 10 map units. The release matches 330 thinker dispatches, two typed door comparisons, all 28 ordered height checks, 4,000 indexed bytes, and 4,472 per-address stores. It takes 26.74 seconds and 2,065 positions. Recasting from the post-movement pose changes both fractions by eight fixed-point units while still selecting the same door, so the retained physical packets distinguish the action order.

Display 1078 reaches actor 101's first shotgun discharge from the accepted westbound world. One companion checkpoint runs under the same stock b12128 runtime and hardware lock. Its 120 terminal packets use 1,739 positions. The four ordered walks cover auto-aim and three pellets. The callback consumes 17 gameplay RNG draws, creates puffs 331 and 332, and dispatches their vertical movement in the same tic. PrBoom+ matches the world, 4,000 indexed pixels, and 4,563 per-address stores. The measured release uses 4,189 positions in 35.32 seconds.

The first 1085 attempt found two nonzero F16 residues where the weapon and flash packets both needed a zero Y byte. The revised stock rows select the ready origin directly from one live source. The retry preserves the exact F16 check, matches all 4,000 pixels and 4,512 ordered writes, and publishes in 27.85 seconds at 2,540 positions.

The continuous stock run unlinks puff 332 from its sector on display 1090 and retires its thinker on 1091. Puff 331 follows the same sequence on 1093 and 1094. The live allocation cursor remains 333. Display 1094 publishes all 4,000 indexed pixels in 26.86 seconds at 2,286 positions.

A second display 1024 release links the stock BSP selector, signed projection, wall basis and scale, and recurrent clipping directly into the draw schedule. Its stock plane writer and sampler consume the resulting spans, with wall material calculations, span scheduling, actor projection, and overlay scheduling on the host. The combined release takes 49.36 seconds and 5,839 positions and matches 30 wall ranges, 263 clip columns, 56 scale endpoints, all 4,000 indexed bytes, and all 4,540 per-address stores. The preceding text is restored and the handoff matches untouched Bonsai. A CPU replay from the physical geometry rejects a second host BSP walk and still matches every store.

The continuing launcher checks every physical ticker and render link, actual snapshot restore, device position charges, and the publication clock before reusing an accepted release. It rejects a spliced ticker history, omitted charges, a forged duration, and a 17,001-position predecessor. The archive can regenerate the opening text snapshots with `python -m runtime.combat_route_text_backfill`. [Opening route receipts](../evidence/stock-hardware/e1m4-route-opening.json)

The native draw observer captures 153 consecutive displays through 1172. It records missing source-sample jobs for unsupported translucent column instrumentation while preserving draw descriptors and framebuffer writes. All 153 indexed hashes match the independent state trace. The first 16 displays match the renderer events recorded by both observer versions. Reproduce the capture with `python -m runtime.combat_route_native_draws` and the observer build receipt, the route IWAD, and the imp-defeat CPU receipt.

Prepare the next supported command with `runtime.combat_route_first_actor --prepare-capped` using the last accepted `simulation` directory. The combined launcher consumes the resulting manifest and keeps native comparisons after candidate publication.

```powershell
python -B -m runtime.combat_route_segment --study $study --archive $archive `
  --prepared $prepared --state-reference $stateTrace --draw-reference $drawTrace `
  --renderer-work $transport --output $frame --render-history $history `
  --south-planes-manifest $southPlanes
```

The optional south geometry stage takes previously emitted calibration posts and a pinned model directory. The launcher uses their camera envelopes to prepare the code. It computes the actual geometry from the new physical ticker result after release.

Use `--extended-text` for a continuing history beyond the original context capacity. The extended wrapper uses the same stock Prism runtime and the same pinned Bonsai shards.

`python -B -m runtime.combat_route_resume` takes an accepted run directory, an end display, and the shared model directory for the admitted region. It attests already accepted text snapshots once at batch startup and records that time separately. Each timed release binds the immediate parent and restores its text snapshot, executes the command, and publishes the indexed frame. The runner writes the named checkpoint after the range passes. If a later display stops at a guard, the most recent accepted display directory remains the resume point.

Crossing line 307 at display 1102 creates lift thinker 333 and its first dispatch lowers sector 33 by four map units. The GTX 1080 release matches 220 ordered height checks, 4,000 indexed pixels, and 4,636 per-address stores in 29.23 seconds at 3,299 positions. Display 1106 picks up the armor bonus during the lift's ordered height checks. Display 1107 retires the remaining thinker in its native slot. Displays 1111 and 1115 collect and retire the two health bonuses in their respective tics. Their releases use 3,091 and 2,829 positions in 30.44 and 32.76 seconds. The carried inventory has 67 health and one armor point after the second pickup.

The wide plane profile handles the larger gaps and distance-one spans revealed by the descending camera. Before sampling, the host can shift an out-of-range flat origin by a whole texture period. The original stock descriptor remains in the plane receipt.

Historical text snapshots can be stored in a verified solid archive. Batch startup checks the archive and member hashes against the existing physical seal. Resuming from a frame requires its immediate text snapshot on disk, which can be extracted from the archive if that frame was archived.

Display 1136 uses the original stock slide arithmetic with two ordered relinks. Fireball 334 spawns and moves in the same tic. The complete frame matches all 4,679 per-address writes in 53.76 seconds at 3,056 positions. The late weapon companion carries shell count and extra light into the typed world for the renderer. At 1143, all seven pellets hit imp 29, allocate seven blood thinkers, and take its health from 60 to −5. The GTX 1080 matches 56 ordered RNG draws and all 4,929 per-address writes in 43.64 seconds at 4,780 positions.

At 1144, the imp's fireball deals nine damage, armor saves one, and the player ends at 59 health and no armor. The same tic includes actor 101's three pellets and two wall puffs. The stock companion uses a 4,096-position context for its 2,209 positions. The frame ledger charges 5,948 positions across player motion, weapon, ticker, planes, sampling, palette, and text. The GTX 1080 publishes the matching frame in 58.11 seconds with all 5,431 per-address writes exact.

The carried CPU proof continues from the shotgun trigger at 1140 through display 1172. The imp reaches state 461 with an indefinite timer at 1169. The player finishes with 59 health and nine shells. PrBoom+ matches the full indexed framebuffer and the ordered writes on all 33 frames. The late weapon cooldown after 1149 uses the source state table. [Carried CPU proof](../evidence/stock-cpu/e1m4-imp-route-tail.json)

The GTX 1080 exposed an inexact wrap operation on the 129-texel weapon patch at display 1150. The sampler uses its existing linear addressing path for tall patches when every lane, including packet padding, stays within the same wrap interval. The input still comes from the current camera and weapon state. The native draw descriptors, model, and Prism runtime are preserved.

Use the late south plane manifest and `--translucency` for the batch beginning at 1136. At 1149 start a new range with the extended native state trace. Its selected inputs are neutral through 1172. The runner preserves the original IWAD's command bytes and binds the neutral input as a separate command artifact where they differ.

Stock Prism b12128 on the GTX 1080 carried the prepared route through all 149 consecutive displays from 1024 to 1172. Every indexed frame and its per-address write history match PrBoom+. Display 1144 used the most positions at 5,948, and display 1145 took the longest at 82.45 seconds from release to indexed publication. The final display took 30.23 seconds at 2,360 positions. The player finishes with 59 health, zero armor, and nine shells. Imp 29 reaches permanent corpse state 461 on display 1169. The prepared route uses host-assisted geometry, source callbacks, and the source weapon cooldown after 1149. [Hardware receipts](../evidence/stock-hardware/e1m4-route-opening.json)

An earlier CPU door probe projects the player from accepted display 1027 and stages the ancillary world for display 1072. Clearing the Use bit suppresses the transition. Its carry controls also distinguish lift thinker 333 from a recycled ID and require the armor's native queue timestamp and deferred retirement.
