"""Rebind the turned discharge's composited frame to continuing Bonsai history."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from runtime import combat_discharge_sampler_stock as sampler, stock_launcher
from runtime.stock_session import digest, encode, read, require, save_exact


def predecessor_frames(sample_root, prior):
    return [*prior, *[[tic, str(sample_root / f"yaw-minus-19-{tic}/full")]
                      for tic in range(sampler.FIRST_TIC, sampler.LAST_TIC)]]


def rebind(study, archive, sample_root, output):
    overlay, history, original, prior = sampler.bind(study, archive)
    branch = "yaw-minus-19"
    final = sample_root / f"{branch}-{sampler.LAST_TIC}"
    stage = read(final / "sampler.verified.json")
    resolved = final / stage["indexed_artifact"]
    raw = final / "full.indexed"
    sample_proof = read(sample_root / "sampler.verified.json")
    image = resolved.read_bytes()
    image_sha = digest(image)
    require(stage == sample_proof["branches"][branch][-1] and sample_proof["stock_execution_verified"]
            and sample_proof["runtime_revision"] == stock_launcher.REVISION
            and stage["frame_epoch"] == sampler.LAST_TIC and len(image) == overlay.q.FRAME_SIZE
            and stage["indexed_artifact"] == "composited.indexed"
            and image_sha == stage["indexed_sha256"]
            and stage["text_handoff_indexed_sha256"] == digest(raw.read_bytes()) != image_sha,
            "Expected a stock-resolved turned discharge with a distinct raw text handoff")
    previous = predecessor_frames(sample_root, prior)
    output.mkdir(parents=True, exist_ok=False)
    preceding, pins = history.bind_history(previous, sampler.LAST_TIC, output / "preceding")
    label = f"frame {sampler.LAST_TIC} {image_sha}"
    history_path = output / "resolved.history.txt"
    save_exact(history_path, preceding.read_bytes() + (label + "\n").encode("ascii"))
    snapshot = output / "resolved.text-state.bin"
    prefix = output / "resolved"
    state_prefix = output / "state"
    with patch.multiple(overlay, PROBE=history.probe, bind_launch=history.bind_launch):
        model, immutable, stamps, base = overlay.bind_launch(overlay.CHECKPOINT, original)
    require(all(overlay.identity(Path(path)) == stamp for path, stamp in stamps.items()), "Stock sampler pins changed")
    pins |= immutable | {str(path): overlay.stock.digest(path) for path in (resolved, raw, history_path)}
    started = perf_counter()
    with overlay.runtime.hardware_lock():
        overlay.stock.arm(prefix, (history.probe, "--reference", overlay.stock.RUNTIME, base, label, preceding), pins)
        overlay.stock.arm(state_prefix, (history.probe, "--text-state-check", overlay.stock.RUNTIME,
                                        model, history_path, snapshot), pins)
    seconds = perf_counter() - started
    language = overlay.lazy.one(overlay.runtime.read_events(prefix.with_suffix(".json")), "handoff")
    state = overlay.lazy.one(overlay.runtime.read_events(state_prefix.with_suffix(".json")), "text_state_check")
    require(bytes(language["visible_utf8"]) == label.encode("ascii")
            and state["next_exact"] and state["parked_text"] == language["text_after_result"]
            and state["pending_token"] == language["token_ids"][-1]
            and state["snapshot_sha256"] == overlay.stock.digest(snapshot)
            and state["bytes"] == snapshot.stat().st_size,
            "Restored sampler text does not match the untouched Bonsai result")
    save_exact(prefix.with_suffix(".indexed"), image)
    report = state | {"schema": "e1m4-composited-discharge-text-stock-v1", "runtime_revision": stock_launcher.REVISION,
                      "indexed_sha256": image_sha, "raw_indexed_sha256": stage["text_handoff_indexed_sha256"],
                      "physical_sampler_receipt_sha256": overlay.stock.digest(final / "sampler.verified.json"),
                      "handoff_sha256": overlay.stock.digest(prefix.with_suffix(".json")),
                      "history_sha256": overlay.stock.digest(history_path), "snapshot": snapshot.name,
                      "elapsed_seconds": seconds}
    save_exact(output / "resolved.text-anchor.json", encode(report))
    return report


@contextmanager
def resolved_parent(overlay, history, sample_root, prior, directory):
    """Make the ordinary sampler consume the verified composited-frame anchor."""
    prefix = directory / "resolved"
    anchor = directory / "resolved.text-anchor.json"
    signed = read(anchor)
    final = sample_root / f"yaw-minus-19-{sampler.LAST_TIC}"
    stage = final / "sampler.verified.json"
    image = prefix.with_suffix(".indexed")
    handoff = prefix.with_suffix(".json")
    require(signed["snapshot"] == "resolved.text-state.bin", "Unexpected composited text snapshot path")
    snapshot = directory / signed["snapshot"]
    require(signed["schema"] == "e1m4-composited-discharge-text-stock-v1"
            and signed["runtime_revision"] == stock_launcher.REVISION and signed["next_exact"]
            and signed["physical_sampler_receipt_sha256"] == overlay.stock.digest(stage)
            and signed["handoff_sha256"] == overlay.stock.digest(handoff)
            and signed["snapshot_sha256"] == overlay.stock.digest(snapshot)
            and signed["indexed_sha256"] == overlay.stock.digest(image) == read(stage)["indexed_sha256"]
            == overlay.stock.digest(final / "composited.indexed"), "Composited stock text anchor changed")
    previous = [*predecessor_frames(sample_root, prior), [sampler.LAST_TIC, str(prefix)]]
    original_carry = overlay.text_carry

    def bind_history(frames, epoch, output):
        require(list(frames) == previous and epoch == sampler.LAST_TIC + 1, "Composited stock parent changed")
        penultimate, pins = history.bind_history(frames[:-1], sampler.LAST_TIC, output.with_name(output.name + "-before"))
        label = f"frame {sampler.LAST_TIC} {signed['indexed_sha256']}"
        events = overlay.runtime.read_events(handoff)
        emitted = overlay.lazy.one(events, "handoff")
        require(bytes(emitted["visible_utf8"]) == label.encode("ascii")
                and emitted["text_after_result"] == signed["parked_text"], "Composited text handoff changed")
        path = output.with_suffix(".history.txt")
        save_exact(path, penultimate.read_bytes() + (label + "\n").encode("ascii"))
        require(overlay.stock.digest(path) == signed["history_sha256"], "Composited visible history changed")
        pins |= {str(path): signed["history_sha256"], str(image): signed["indexed_sha256"],
                 str(handoff): signed["handoff_sha256"], str(stage): signed["physical_sampler_receipt_sha256"]}
        return path, pins

    def text_carry(path, rows):
        # The resolved handoff and serialized state come from separate native
        # probe calls. The sampler's existing anchor reader verifies both.
        return (None, None) if path == prefix else original_carry(path, rows)

    with patch.multiple(overlay, PROBE=history.probe, bind_launch=history.bind_launch,
                        bind_history=bind_history, text_carry=text_carry):
        yield previous, anchor


def probe_successor(study, archive, sample_root, directory, staged, output):
    """Test the actual successor restore with a diagnostic draw stream."""
    overlay, history, original, prior = sampler.bind(study, archive)
    output.mkdir(parents=True, exist_ok=False)
    with resolved_parent(overlay, history, sample_root, prior, directory) as (previous, anchor):
        report = overlay.run(staged, output / "full", 0, original=original, frame_epoch=sampler.LAST_TIC + 1,
                             previous_frames=previous, persist_text=True, prior_text_anchor=anchor)
    require(report["prior_text_restored"] and report["untouched_text_control_matched"], "Stock successor did not restore")
    result = report | {"scope": "Stock text continuation using a diagnostic draw stream"}
    save_exact(output / "successor-text.verified.json", encode(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "sampler", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--parent", type=Path, help="Checked composited text anchor directory")
    parser.add_argument("--successor-draws", type=Path, help="Diagnostic typed sampler input from an existing frame")
    args = parser.parse_args()
    if bool(args.parent) != bool(args.successor_draws):
        parser.error("--parent and --successor-draws are used together")
    common = [path.resolve(strict=True) for path in (args.study, args.archive, args.sampler)]
    output = args.output.resolve()
    result = (probe_successor(*common, args.parent.resolve(strict=True), args.successor_draws.resolve(strict=True), output)
              if args.parent else rebind(*common, output))
    print({"snapshot_sha256": result.get("snapshot_sha256", result.get("text_state_sha256")),
           "restored": result.get("prior_text_restored")}, flush=True)


if __name__ == "__main__":
    main()
