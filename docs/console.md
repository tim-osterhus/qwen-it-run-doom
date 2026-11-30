# Standalone DOOM console

Run from the checkout with Python 3.10 or later. The continuous stock route requires Python 3.11 or later.

```sh
python -m console
```

Open [the local console](http://127.0.0.1:8000/). Pass `--port` to select another port. The browser talks to a Python standard-library server on loopback. The demo uses files in this checkout and works offline.

- **Manual** shows the actions admitted from the current frame. Choose **Forward** at tic 1020, then **Turn** from the resulting tic 1021.
- **Autoplay** runs the same route with a fixed policy. **Step** issues one action. **Run** continues through the available route, and **Pause** lets the action already submitted finish.
- **Replay** lets you play or scrub through the two-turn demo or either Colab recording. **Restart** returns the interactive session to the capture at tic 1020.

Tic 1020 is a stock Prism GTX 1080 capture. Tics 1021 and 1022 are the recorded CPU-qualified continuation. Its carried state, thinker order, RNG and indexed pixels were compared with PrBoom+. The demo checks the recorded frame and palette hashes at startup. All three frames are 80×50 indexed images displayed using the first 768 bytes of the Freedoom Phase 1 `PLAYPAL` lump from the pinned IWAD. [Verification receipt](../evidence/two-command.json) · [Freedoom license](../console/FREEDOOM-LICENSE.txt)

## Watch the Colab L4 runs

Choose **Replay → Colab L4 Route A** or **Route B**, then **Play**. Playback runs at ten publications per second. Route A includes the spawn and 224 post-spawn frames through tic 764. Route B includes the spawn and 135 post-spawn frames through tic 479. A held command can advance multiple tics between publications. The console checks each recording manifest and indexed frame against its SHA-256 pin. Playback uses the accepted GPU frames and leaves the interactive session unchanged. [Colab verification](e1m4-colab.md) · [Recording manifests](../console/recordings)

## Run a live opening choice on Linux

Use Linux, Python 3.11 or later, an NVIDIA L4, and the software listed in the pinned Hugging Face instructions. Follow the download and extraction steps to prepare the `choice` directory and `downloads/manifest.json`. The original upstream vision model and projector are part of that preparation. Launch from this Git checkout, substituting the paths where you prepared the files.

```sh
python -m console --opening-fixture /path/to/choice /path/to/downloads/manifest.json \
  --stock-workspace ./console-jobs
```

Open **Manual** and click **Let Bonsai choose**, or choose **Autoplay → Step**. The console starts at the saved normal-spawn frame. Bonsai selects Left or Right in stock Prism, and the console displays the result after the fixture verifier accepts it. Restart restores the same spawn. Each attempt uses a new job directory with a log and saved output. The fixture covers one vision choice from a fixed opening state, with separate results for the L4-verified right turn and the CPU-reference left turn. The extended Colab recordings use a larger host runner and command tapes. [Pinned fixture downloads and requirements](https://huggingface.co/millrace-ai/qwen-it-run-doom/blob/84d881c20c6080dfdbe378bac7ff476121c69d18/repro/README.md)

## Play two live turns

Use a qualified navigation bundle with its stock Prism b12128 runtime, Bonsai 2 4B shards, native references, and accepted tic 1020 snapshot. The [navigation guide](e1m4-navigation.md#make-and-check-the-cpu-bundle) explains how to prepare the bundle. The console also checks it on startup before allowing any turn.

```powershell
python -B -m console --stock-bundle $bundle --stock-workspace $consoleJobs
```

Set `$bundle` to the prepared navigation bundle JSON and `$consoleJobs` to a writable directory for worker jobs and verification files. Open [the local console](http://127.0.0.1:8000/). In **Manual**, choose **Forward** or **Backward**, wait for tic 1021 to be accepted, then choose **Turn**. The Turn job receives the first job's accepted head and text carry. The route ends at tic 1022. Restart returns to the pinned anchor and preserves previous job receipts. Each release requires a free GTX 1080 and can take longer in the browser than its published frame time, because runner preparation and native acceptance surround the measured interval.

The console calls the repository's [navigation worker](../runtime/navigation_worker.py) directly. It requires the stock runner's local toolchain and assets. The launch has no Odysseus server or configuration dependency. **Autoplay** uses the fixed Forward → Turn policy unless vision is configured.

## Let Bonsai choose the next turn

Use the stock Prism b12128 `llama-server` executable, the upstream Ternary Bonsai 2 4B PQ2_0 GGUF, and its matching Q8_0 `mmproj` file. Pass the three vision options alongside either a navigation bundle or a prepared continuous stock route configuration. [Bonsai model files and vision instructions](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf#image--text)

```powershell
python -B -m console --stock-route-config $routeConfig --stock-workspace $consoleJobs `
  --vision-runtime $llamaServer --vision-model $bonsaiGGUF --vision-projector $bonsaiMmproj
```

Open **Autoplay** and click **Step** to take one turn or **Run** to continue until the runner has no admitted actions. The policy receives the latest accepted indexed frame as a color PNG and the action IDs admitted from that state. The vision process exits before the game worker takes the GPU. A failed decision leaves the accepted frame available for retry. Per-decision receipts under `$consoleJobs/vision/` link the observed frame hash, state ID, model output, and latency.

The prepared route advances through commands with stock runner coverage. A frame with one admitted command still goes through vision inference. For an opening state that admits both Forward and Backward, launch with the two-turn navigation bundle. See [Bonsai self-play](autoplay.md) for qualification scope.

## Live runner interface

The browser uses `GET /api/session`, `POST /api/turn`, and `POST /api/reset`. A turn supplies the accepted public `parent_id` and exactly one action ID or `scripted: true`. The response contains the new accepted frame, the actions it admits, and the session history. A failed or stale turn leaves the accepted head available. Session snapshots mark an in-flight turn as pending. `GET /api/replay` serves the optional recorded route separately.

To connect a verified live runner, pass it as `runner` to `console.server.build_server` in place of the default `RecordedRunner`. The adapter supplies the initial accepted frame, the current action IDs and four-byte packets, and a `submit(parent_state_id, packet)` method. The runner owns the game journal and validation. To support Restart, it supplies an optional `reset()` that restores the journal and returns the new anchor in one operation. A runner without this method rejects Restart. Its submit method should return only after accepting the physical successor. It supplies the runner's state ID, tic, 4,000 indexed bytes, and verification metadata. The session checks continuity and serializes turn admission. See [the runner contract](../console/runner.py).

The navigation adapter delegates moves to the navigation worker. Its [interactive supervisor](../runtime/interactive_run.py) runs the selected hardware route, and [stock session acceptance](../runtime/stock_session.py) checks the native trace before the console updates the image. Pass a `policy(frame, action_ids)` callable to `build_server` to select an admitted action from the last accepted image. The session holds one turn slot during the decision, and the accepted image remains readable while the policy works. [Stock qualification status](stock-forward-turn.md) · [Bonsai self-play](autoplay.md)
