"""Append a resolved frame to a retained history through stock Prism."""

import argparse
import os
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

from runtime import combat_discharge_sampler_stock as sampler, stock_launcher
from runtime.combat_discharge_text import predecessor_frames
from runtime.stock_session import digest, encode, read, require, save_exact


SOURCE_ANCHOR = '        if (argc == 6 && std::wstring(argv[1]) == L"--reference") {'
APPEND = r'''        if (argc == 8 && std::wstring(argv[1]) == L"--commit-frame") {
            const auto history = frame_history(argv[4]);
            const Stock stock(argv[2], true, true);
            auto model = stock.model(argv[3], false);
            auto text = history_context(stock, model.get());
            const auto parked = park_history(stock, model.get(), text.get(), history, fs::path(argv[6]));
            std::cout << "{\"event\":\"restored_previous\",\"parked_text\":" << parked << "}" << std::endl;
            history_handoff(stock, model.get(), text.get(), parked, fs::path(argv[5]).u8string(),
                            history.size(), fs::path(argv[7]));
            return 0;
        }
'''


def indexed_entry(source):
    """Allow a turned frame to publish raw stores without a duplicate text append."""
    changes = (
        ("const fs::path &prior_text, bool carry_text) {", "const fs::path &prior_text, bool carry_text, bool indexed_only) {"),
        ("    history_handoff(stock, model, text.get(), parked, \"frame \" + std::to_string(frame_epoch)",
         "    if (!indexed_only) history_handoff(stock, model, text.get(), parked, \"frame \" + std::to_string(frame_epoch)"),
        ('        require((argc >= 8 && argc <= 11) && std::wstring(argv[1]) == L"--run" && std::stoi(argv[7]) == 2,',
         '        const bool indexed_only = argc == 9 && std::wstring(argv[1]) == L"--run-indexed";\n'
         '        require((argc >= 8 && argc <= 11) && '
         '(indexed_only || std::wstring(argv[1]) == L"--run") && std::stoi(argv[7]) == 2,'),
        ("frame_epoch, history, prior_text, carry_text);", "frame_epoch, history, prior_text, carry_text, indexed_only);"),
    )
    for before, after in changes:
        require(source.count(before) == 1, "Archived probe changed its indexed publication entry")
        source = source.replace(before, after)
    return source


def build(archive, output, *, extended=False):
    original = archive / ("long-history-probe-12288" if extended else "long-history-probe")
    output.mkdir(parents=True, exist_ok=False)
    source = (original / "probe.cpp").read_text(encoding="utf-8")
    require(source.count(SOURCE_ANCHOR) == 1, "Stock launch wrapper no longer has the expected reference entry")
    source = indexed_entry(source.replace(SOURCE_ANCHOR, APPEND + SOURCE_ANCHOR))
    save_exact(output / "probe.cpp", source.encode("utf-8"))
    save_exact(output / "build.cmd", (original / "build.cmd").read_bytes())
    header = (original / "publication.hpp").read_bytes()
    if extended:
        anchor = b"rows.size() <= 128"
        require(header.count(anchor) == 1 and b"params.n_ctx = 12288;" in header,
                "Extended Bonsai archive changed its admitted text context")
        header = header.replace(anchor, b"rows.size() <= 192")
    save_exact(output / "publication.hpp", header)
    with (output / "build.log").open("xb") as log:
        subprocess.run((os.environ["ComSpec"], "/d", "/c", "build.cmd"), cwd=output, check=True,
                       timeout=90, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    return output / "probe.exe"


def run(study, archive, sample_root, reference, output):
    overlay, history, original, prior = sampler.bind(study, archive)
    staged = sample_root / "yaw-minus-19-1024"
    sealed = read(staged / "sampler.verified.json")
    indexed = staged / "composited.indexed"
    image = indexed.read_bytes()
    independent = read(reference / "resolved.text-anchor.json")
    image_pin = digest(image)
    require(len(image) == overlay.q.FRAME_SIZE and sealed["indexed_sha256"] == image_pin
            == independent["indexed_sha256"] and sealed["indexed_artifact"] == indexed.name
            and independent["physical_sampler_receipt_sha256"] == overlay.stock.digest(staged / "sampler.verified.json"),
            "Resolved image does not bind the verified physical sampler")
    output.mkdir(parents=True, exist_ok=False)
    previous = predecessor_frames(sample_root, prior)
    earlier, pins = history.bind_history(previous, sampler.LAST_TIC, output / "previous")
    preceding = Path(previous[-1][1]).resolve(strict=False)
    earlier_events = overlay.runtime.read_events(preceding.with_suffix(".json"))
    saved, saved_pin = overlay.text_carry(preceding, earlier_events)
    require(saved is not None, "The preceding physical sampler has no text snapshot")
    with patch.multiple(overlay, PROBE=history.probe, bind_launch=history.bind_launch):
        model, immutable, stamps, _ = overlay.bind_launch(overlay.CHECKPOINT, original)
    require(all(overlay.identity(Path(path)) == stamp for path, stamp in stamps.items()), "Archive pins changed")
    program = build(archive, output / "transport")
    snapshot = output / "resolved.text-state.bin"
    result = output / "resolved"
    label = f"frame {sampler.LAST_TIC} {image_pin}"
    pins |= immutable | {str(program): overlay.stock.digest(program), str(saved): saved_pin, str(indexed): image_pin}
    started = perf_counter()
    with overlay.runtime.hardware_lock():
        overlay.stock.arm(result, (program, "--commit-frame", overlay.stock.RUNTIME, model, earlier,
                                   label, saved, snapshot), pins)
    elapsed = perf_counter() - started
    events = overlay.runtime.read_events(result.with_suffix(".json"))
    parked = overlay.lazy.one(events, "restored_previous")["parked_text"]
    handoff = overlay.lazy.one(events, "handoff")
    _, snapshot_pin = overlay.text_carry(result, events)
    old_receipt = reference / "resolved.json"
    require(overlay.stock.digest(old_receipt) == independent["handoff_sha256"], "Independent handoff hash changed")
    wanted = overlay.lazy.one(overlay.runtime.read_events(old_receipt), "handoff")
    require(parked == overlay.lazy.one(earlier_events, "handoff")["text_after_result"]
            and handoff == wanted and snapshot_pin == independent["snapshot_sha256"],
            "Append from the previous stock text state changed the reference result")
    save_exact(result.with_suffix(".indexed"), image)
    final_history = earlier.read_bytes() + (label + "\n").encode("ascii")
    require(digest(final_history) == independent["history_sha256"], "Appended visible history differs")
    save_exact(output / "resolved.history.txt", final_history)
    save_exact(output / "resolved.text-anchor.json", encode(independent | {
        "handoff_sha256": overlay.stock.digest(result.with_suffix(".json")),
        "elapsed_seconds": elapsed,
    }))
    save_exact(output / "handoff.verified.json", encode({
        "schema": "qwen-it-run-doom.retained-stock-frame-handoff.v1", "runtime_revision": stock_launcher.REVISION,
        "frame": sampler.LAST_TIC, "indexed_sha256": image_pin, "previous_snapshot_sha256": saved_pin,
        "snapshot_sha256": snapshot_pin, "untouched_handoff_matches": True,
        "stock_handoff_wall_seconds": elapsed, "launcher_sha256": pins[str(program)],
        "scope": "Hardware language history append from the preceding retained state",
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "archive", "sampler", "reference", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run(*(getattr(args, key).resolve() for key in ("study", "archive", "sampler", "reference", "output")))
