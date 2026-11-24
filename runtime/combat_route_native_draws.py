"""Capture independent PrBoom+ render stores for the sealed E1M4 command route."""

import argparse
from collections import Counter
import gzip
from importlib import import_module
import os
from pathlib import Path
import subprocess
from time import monotonic

from runtime import navigation_native
from runtime.stock_session import digest, encode, read, require, save_exact


def capture(study, build_receipt, iwad, reference, output):
    pinned_build = read(build_receipt)
    exe = Path(pinned_build["exe"]).resolve(strict=True)
    require(digest(exe.read_bytes()) == pinned_build["exe_sha256"], "PrBoom+ observer executable changed")
    state_reference = read(reference)
    require(state_reference["schema"] == "e1m4-route-imp-defeat-v1", "Expected the independently verified imp-defeat route")
    first, last = 1020, state_reference["source_last_display"]
    navigation_native._oracle(study)
    capture_window = import_module("capture_window")
    require(Path(capture_window.__file__).resolve().parent == study.resolve(strict=True) / "oracle",
            "Loaded an unexpected PrBoom+ capture recipe")
    source = capture_window.base
    argv = list(source.ARGS)
    argv[argv.index("-iwad") + 1] = str(iwad.resolve(strict=True))
    output.mkdir(parents=True, exist_ok=False)
    cfg = output / "trace.cfg"
    save_exact(cfg, source.CONFIG.encode("ascii"))
    env = {name: value for name, value in os.environ.items() if not name.startswith(("STRIP8_", "TT_", "LF_", "OR_"))}
    env.update(SDL_VIDEODRIVER="dummy", SDL_RENDER_DRIVER="software", STRIP8_FRAME=str(first), STRIP8_TRACE="1")
    raw = output / "observer.stdout"
    started = monotonic()
    with raw.open("xb") as witness:
        subprocess.run((str(exe), "-config", str(cfg), *argv), cwd=exe.parent, env=env, stdin=subprocess.DEVNULL,
                       stdout=witness, stderr=subprocess.STDOUT, timeout=90, check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    require(raw.stat().st_size <= 128 * 1024**2, "Detailed PrBoom+ observer trace exceeds 128 MiB")
    trace = output / "draws.native.log.gz"
    frames, counts = {}, Counter()
    played_demo = None
    with (raw.open("rb") as rows, trace.open("xb") as stream,
          gzip.GzipFile(filename="", mode="wb", fileobj=stream, compresslevel=4, mtime=0) as filtered):
        for line in rows:
            row = line.split()
            if not row:
                continue
            tag = row[0]
            if tag == b"B4_LOADED_DEMO":
                from_iwad, size, coded = row[1:]
                demo = bytes.fromhex(coded.decode("ascii"))
                require(from_iwad == b"1" and len(demo) == int(size), "PrBoom+ did not play the supplied IWAD demo")
                played_demo = digest(demo)
            if tag == b"N4_TIC":
                counts = Counter()
                display = int(row[1])
                require(display not in frames, f"PrBoom+ repeated display {display}")
                frames[display] = counts
            if tag.startswith((b"RF_", b"OR_", b"RJ_UNSUPPORTED")) and tag != b"RF_HASH":
                counts[tag.decode("ascii")] += 1
            if tag == b"RF_END":
                indexed = bytes.fromhex(row[2].decode("ascii"))
                require(len(indexed) == 4000
                        and digest(indexed) == state_reference["indexed_sha256"][row[1].decode("ascii")],
                        f"Detailed observer changed indexed display {row[1].decode('ascii')}")
            if tag.startswith((b"RF_", b"OR_", b"N4_TIC", b"B4_LOADED_DEMO", b"FS_DEMO", b"RJ_UNSUPPORTED")):
                filtered.write(line.rstrip(b"\r\n") + b"\n")
    require(played_demo == state_reference["played_demo_sha256"], "Detailed observer played a different command stream")
    require(list(frames) == list(range(first, last + 1))
            and all(count["RF_END"] == 1 and count["RF_D"] > 0 and count["RF_W"] >= 4000 for count in frames.values()),
            "Detailed PrBoom+ route has missing indexed frames or draw stores")
    receipt = {"schema": "e1m4-route-independent-native-draws-v1", "observer_exe_sha256": pinned_build["exe_sha256"],
               "trace_sha256": digest(trace.read_bytes()), "demo_sha256": played_demo,
               "reference_sha256": digest(reference.read_bytes()), "iwad_sha256": digest(iwad.read_bytes()),
               "all_indexed_hashes_match_reference": True, "frames": frames, "elapsed_seconds": monotonic() - started}
    save_exact(output / "verified.json", encode(receipt))
    raw.unlink()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "build-receipt", "iwad", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = capture(args.study, args.build_receipt, args.iwad, args.reference, args.output.resolve())
    print(f"Verified {len(result['frames'])} PrBoom+ indexed frames and captured their native store journal")


if __name__ == "__main__":
    main()
