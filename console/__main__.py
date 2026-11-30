"""Serve the standalone DOOM console on 127.0.0.1.

Choose recorded evidence, live navigation, or a prepared stock route. The
optional vision policy runs in its own stock Prism process for each turn.
"""

import argparse
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m console", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000, help="loopback port (default 8000)")
    stock_mode = parser.add_mutually_exclusive_group()
    stock_mode.add_argument("--stock-bundle", type=Path, help="prepared navigation bundle")
    stock_mode.add_argument("--stock-route-config", type=Path, help="prepared continuous stock route configuration")
    stock_mode.add_argument("--opening-fixture", nargs=2, metavar=("CHOICE_DIR", "MANIFEST"), type=Path,
                            help="published Linux L4 opening choice and its manifest")
    parser.add_argument("--stock-workspace", type=Path, help="directory for stock jobs and logs")
    parser.add_argument("--vision-runtime", type=Path, help="stock Prism llama-server executable")
    parser.add_argument("--vision-model", type=Path, help="upstream Bonsai 2 4B vision-capable GGUF")
    parser.add_argument("--vision-projector", type=Path, help="matching Bonsai 2 4B Q8_0 mmproj")
    args = parser.parse_args(argv)
    if not 0 < args.port < 65536:
        parser.error("port must be 1-65535")
    live = args.stock_bundle is not None or args.stock_route_config is not None or args.opening_fixture is not None
    if live != (args.stock_workspace is not None):
        parser.error("give --stock-workspace with a live bundle, route configuration or opening fixture")
    vision = (args.vision_runtime, args.vision_model, args.vision_projector)
    if any(vision) and (not all(vision) or not live or args.opening_fixture is not None):
        parser.error("all three vision options and a live stock route or bundle are required for vision")

    from .runner import RunnerError
    from .server import build_server

    runner, what = None, "recorded evidence"
    try:
        if args.stock_bundle is not None:
            from .stock_runner import StockRunner

            print("console: checking the stock bundle on CPU...", file=sys.stderr, flush=True)
            runner = StockRunner(args.stock_bundle, args.stock_workspace)
            what = runner.source
        elif args.stock_route_config is not None:
            from .stock_route_runner import StockRouteRunner

            runner = StockRouteRunner(args.stock_route_config, args.stock_workspace)
            what = runner.source
        elif args.opening_fixture is not None:
            from .opening_runner import OpeningRunner

            if not sys.platform.startswith("linux"):
                raise RunnerError("The published opening fixture requires Linux and an NVIDIA L4")
            if sys.version_info < (3, 11):
                raise RunnerError("The published opening fixture requires Python 3.11 or later")
            try:
                runner = OpeningRunner(*args.opening_fixture, args.stock_workspace)
            except OSError as error:
                raise RunnerError("Could not open the L4 fixture, its manifest, or the stock workspace") from error
            what = runner.source
        if all(vision):
            from .server import _read_palette
            from .vision import BonsaiVisionPolicy

            palette = _read_palette()
            policy = BonsaiVisionPolicy(*vision, args.stock_workspace, palette)
            server = build_server(port=args.port, runner=runner, palette=palette, policy=policy)
        else:
            server = build_server(port=args.port, runner=runner)
    except RunnerError as error:
        print(f"console: {error.public_message}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"console: cannot listen on 127.0.0.1:{args.port} ({error.strerror})", file=sys.stderr)
        return 1
    print(f"Console serving {what} at http://127.0.0.1:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
