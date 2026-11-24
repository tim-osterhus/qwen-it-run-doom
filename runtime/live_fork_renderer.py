"""Hold the pinned fork renderer with at most four prepared workers."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.interactive_renderer import (  # noqa: E402
    LEAN_MAX_HOLDERS, LEAN_READY, compact_feedback, render_parallel, run_late_worker,
)


STUDY = (ROOT.parent / "qwenpu-bonsai/work/stock-speed-study/stage5-portability/native4b"
         / "frontier/rethink/frame1000-stock-render/step4b")
READY = (*LEAN_READY, "sampler")
PREFETCH = {"wall": ("planes", "world"), "planes": ("screen",), "world": ("actor",),
            "screen": ("order",), "actor": ("posts",)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def late_worker(role, spec, tile, spec_sha, tile_sha):
    import extended_worker

    args = SimpleNamespace(role=role, spec=Path(spec), tile=Path(tile),
                           late_spec_sha256=spec_sha, late_tile_sha256=tile_sha)
    run_late_worker(extended_worker.worker, args, extended_worker.prepare)


def clip_worker(study, spec, manifest, transport, projection_bus):
    import extended_worker

    worker = extended_worker.worker
    if manifest:
        from runtime.interactive_clip import mount

        feedback = mount(extended_worker.wall, Path(manifest), Path(transport), study)
    else:
        from projection_transport import CAP, checked_bus

        feedback = compact_feedback(extended_worker.wall.dispatch, checked_bus(Path(projection_bus)), CAP)
    with feedback, patch.object(worker, "prepare", extended_worker.prepare):
        sys.argv = [worker.__file__, "clip", spec]
        worker.main()


def launch(stock, study):
    original_hold, original_bind = stock.hold, stock.bind
    original_worker = stock.ExtendedWorker
    manifest = os.getenv("DOOM_FORK_FUSED_CLIP", "")
    transport = os.getenv("DOOM_FORK_CLIP_FEEDBACK_TRANSPORT", "")
    if bool(manifest) != bool(transport):
        raise ValueError("Fused clip requires a checkpoint manifest and the stock clip feedback launcher")
    if manifest:
        manifest, transport = (str(Path(path).resolve(strict=True)) for path in (manifest, transport))
        fused_pins = {"manifest_sha256": digest(Path(manifest)), "transport_sha256": digest(Path(transport))}

    @contextmanager
    def hold(args):
        holders = {}
        tile_bytes = (args.tile / "stock-tile.json").read_bytes()
        if json.loads(tile_bytes)["schema"] != "step4b-stock-renderer-tile-v2":
            raise ValueError("The fork requires an extended stock renderer tile")
        tile_sha = sha256(tile_bytes).hexdigest()
        has_compact_clip = args.projection_bus is not None

        class Worker(original_worker):
            def __init__(self, role, spec, output, stack, **options):
                self.role, self.process, self.prepared = role, None, False
                self.spec, self.output, self.stack, self.options = spec, output, stack, options
                if role not in READY:
                    self.spec_sha = digest(spec)
                holders[role] = self

            def prime(self, *, optional=False):
                if self.process is not None:
                    return
                active = sum(w.process is not None and w.process.poll() is None for w in holders.values())
                if active >= LEAN_MAX_HOLDERS:
                    if optional:
                        return
                    raise RuntimeError(f"No renderer holder available for {self.role}")

                role = self.role
                if role == "clip" and (manifest or has_compact_clip):
                    projection = str(self.options["projection_bus"]) if has_compact_clip else ""
                    command = ("_clip", str(self.spec), manifest, transport, projection)
                elif role not in READY:
                    command = ("_late", role, str(self.spec), str(args.tile), self.spec_sha, tile_sha)
                else:
                    super().__init__(role, self.spec, self.output, self.stack, **self.options)
                    return

                self.error = self.output / f"{role}.worker.stderr.log"
                self.log = self.stack.enter_context((self.output / f"{role}.worker.log").open("x", encoding="utf-8"))
                errors = self.stack.enter_context(self.error.open("xb"))
                self.process = subprocess.Popen(
                    (sys.executable, "-B", str(Path(__file__).resolve()), *command),
                    stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=errors, encoding="utf-8", text=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    env=os.environ | {"QWENPU_RENDER_DEFER_LANGUAGE": "1",
                                      "QWENPU_RENDER_BOUND_RECIPROCAL": str(int(self.options["bounded_reciprocal"]))},
                )
                self.stack.callback(self.close)

            def ready(self):
                if self.role in READY:
                    self.prime()
                if self.process is not None and not self.prepared:
                    super().ready()
                    self.prepared = True

            def run(self, opening, start, binding, shared=False):
                began = perf_counter()
                self.prime()
                self.ready()
                next_workers = ("wall",) if self.role == "clip" and manifest else PREFETCH.get(self.role, ())
                for role in next_workers:
                    holders[role].prime(optional=True)
                super().run(opening, start, binding, shared=shared)
                return perf_counter() - began

        with patch.object(stock, "ExtendedWorker", Worker), original_hold(args) as (workers, pool, immutable):
            if tuple(role for role, worker in holders.items() if worker.prepared) != READY:
                raise RuntimeError("Fork renderer preflight did not prepare its four ready roles")
            immutable.update(ready_workers=READY, deferred_workers=[role for role in workers if role not in READY],
                             lean_worker_limit=LEAN_MAX_HOLDERS, serial_render=True, tile_sha256=tile_sha)
            if manifest:
                if fused_pins != {"manifest_sha256": digest(Path(manifest)), "transport_sha256": digest(Path(transport))}:
                    raise ValueError("Fused clip binding changed during renderer preflight")
                immutable["fused_clip"] = fused_pins
            elif has_compact_clip:
                immutable["compact_producers"] = ("core", "core-clip")
                immutable["compact_feedback_sha256"] = digest(args.projection_bus)
            write(args.output / "renderer-immutable-preflight.json", immutable)
            yield workers, pool, immutable

    def bind(args, immutable):
        inputs, binding, prep = original_bind(args, immutable)
        prep.update({key: immutable[key] for key in ("ready_workers", "deferred_workers", "lean_worker_limit")})
        write(args.output / "renderer-preflight.json", prep)
        return inputs, binding, prep

    def render(args, workers, pool, immutable):
        render_parallel(stock, args, workers, pool, immutable, serial=True)

    with (patch.multiple(stock, hold=hold, bind=bind, render=render),
          patch.dict(os.environ, {"DOOM_FORK_STUDY": str(study), "OPENBLAS_NUM_THREADS": "1"})):
        stock.main()


def main():
    study = Path(os.getenv("DOOM_FORK_STUDY", STUDY)).resolve(strict=True)
    sys.path.insert(0, str(study / "renderer"))

    if sys.argv[1:2] == ["_late"]:
        late_worker(*sys.argv[2:])
    elif sys.argv[1:2] == ["_clip"]:
        clip_worker(study, *sys.argv[2:])
    else:
        import stock_tile

        launch(stock_tile, study)


if __name__ == "__main__":
    main()
