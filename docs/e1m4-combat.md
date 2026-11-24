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

The contiguous shared camera range pushed the existing linked actor projection to 10,335 FFN rows. A sparse selector over the two source-derived yaw values passed the actor tests at 8,997 rows. Three visited BSP partitions change sides during the coast, and the retained projection's slope limit excludes a WAD point at each exact pose. The measured device times cover individual stages. End-to-end stock execution and the 17,000-position and 90-second frame limits remain open for this route.
