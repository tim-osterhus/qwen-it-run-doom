"""Keep the archived renderer's module namespace separate from the release driver."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from runtime import combat_live_draw_stock as draw
from runtime.stock_session import digest, encode, read, require, save_exact


def run(args):
    protocol = sys.stdout
    with redirect_stdout(sys.stderr), draw.prepare(
        args.study, args.archive, args.resources, args.models, defer_language=args.defer_language,
        parallel_layers=args.parallel_layers, draw_outputs=(args.output,),
        two_load_projection=args.two_load_projection,
        prime_projection=args.output.parent / "projection-prime" if args.prime_projection else None,
    ) as producer:
        draw.arm(producer)
        print(json.dumps({"event": "ready"}), file=protocol, flush=True)
        line = sys.stdin.buffer.readline()
        if not line:
            return
        request = json.loads(line)
        post_path = args.output.parent / "ticker/world.json"
        raw = post_path.read_bytes()
        require(request == {"event": "draw", "poststate_sha256": digest(raw)},
                "Renderer did not receive the current ticker world")
        opaque, overlays, positions, report = draw.generate(producer, read(post_path), args.branch, args.output)
        result = encode({"opaque": opaque, "overlays": overlays, "positions": positions, "report": report})
        save_exact(args.output / "result.json", result)
        print(json.dumps({"event": "drawn", "result_sha256": digest(result)}), file=protocol, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "resources", "models", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--branch", required=True, choices=draw.LABELS)
    parser.add_argument("--defer-language", action="store_true")
    parser.add_argument("--parallel-layers", action="store_true")
    parser.add_argument("--two-load-projection", action="store_true")
    parser.add_argument("--prime-projection", action="store_true")
    run(parser.parse_args())
