"""Bind the live pre-XY Use ray to a bounded stock feedback worker."""

from copy import deepcopy
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from runtime import combat_discharge_stock, combat_route_wall_slide, interactive_ticker, stock_launcher
from runtime.stock_session import digest, encode, feedback_complete, read, require, save_exact


def use_program(closure, door):
    bundle, packing = (import_module(name) for name in ("chase_bundle", "ticker_bundle"))
    parts = [part for part in door.ports.parts() if part[0].startswith("ray_")]

    class UseProgram(bundle.ChaseBundle):
        def __init__(self):
            self.circuit, self.ports, self.outputs = packing.combine(parts)
            terminal = self.ports["ray_order"].stages[-1]
            phases = tuple(phase for phase in self.circuit.actions if phase != terminal) + (terminal,)
            self.wire = closure.base.STOCK.wire(self.circuit, phases, self.outputs)

    return UseProgram()


def calls_for(door, program, ingress, pose, buttons, backend):
    post = deepcopy(ingress)
    calls = []

    def invoke(role, words):
        terminal = backend(role, words)
        calls.append({"role": role, "operands": words, "terminal": terminal, "positions": len(program.ports[role].stages)})
        return terminal

    journal = door.apply_use(post, pose, buttons, invoke)
    return post, journal, calls


def artifacts(closure, post, journal, calls, mode):
    return {f"use-post.{mode}.json": closure.continuation.encode(post), f"use-journal.{mode}.json": encode(journal),
            f"use-ports.{mode}.json": encode(calls)}


def prepare(closure, door, ingress, pose, buttons, output, model_path, shared_language):
    """Qualify both accumulation orders and bind the immutable Use model and input."""
    program = use_program(closure, door)
    args = (door, program, ingress, pose, buttons)
    post, journal, calls = calls_for(*args, program.cpu)
    require(calls and (post, journal, calls) == calls_for(*args, partial(program.cpu, reverse=True)),
            "Use did not publish a ray or its accumulation order changed")
    model_path = model_path.resolve()
    shards_path = model_path.with_suffix(".shards.json")
    if not shards_path.exists():
        combat_route_wall_slide.export_model(program, model_path, shared_language)
    shards = read(shards_path)
    base = closure.base.STOCK
    base.stock_models.resolve(model_path, shards["original_monolith_sha256"])
    require(shards["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and shards["shared_sha256"] == combat_discharge_stock.transport.SHARED_SHA,
            "Use worker changed the pinned stock base or shared language")
    cpu = artifacts(closure, post, journal, calls, "cpu")
    for name, raw in cpu.items():
        save_exact(output / name, raw)
    binding = {"model": str(model_path), "shards_sha256": digest(shards_path.read_bytes()),
               "wire_sha256": digest(encode(program.wire)), "charged_positions": sum(call["positions"] for call in calls),
               "input_state_sha256": digest(closure.continuation.encode(ingress)), "buttons": buttons,
               "pose": {key: pose[key] for key in ("x", "y", "angle")},
               "artifacts_sha256": {name: digest(raw) for name, raw in cpu.items()}}
    return post, binding


def physical(closure, door, ingress, pose, buttons, output, binding, expected):
    """Consume the stock Use terminal rows before releasing the regular player XY worker."""
    program = use_program(closure, door)
    model_path = Path(binding["model"])
    shards_path = model_path.with_suffix(".shards.json")
    require(digest(shards_path.read_bytes()) == binding["shards_sha256"]
            and digest(encode(program.wire)) == binding["wire_sha256"]
            and digest(closure.continuation.encode(ingress)) == binding["input_state_sha256"]
            and buttons == binding["buttons"] and all(pose[key] == value for key, value in binding["pose"].items())
            and all(digest(expected[name]) == pin for name, pin in binding["artifacts_sha256"].items()),
            "Prepared Use model, input or CPU candidate changed")
    shards = read(shards_path)
    base = closure.base.STOCK
    model = base.stock_models.resolve(model_path, shards["original_monolith_sha256"])
    require(shards["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and shards["shared_sha256"] == combat_discharge_stock.transport.SHARED_SHA,
            "Use worker changed the pinned stock base or shared language")
    dispatch = base.dispatch
    executable, _, capacity = interactive_ticker.compact_transport(closure, binding["charged_positions"])
    prefix = output / "use-stock"
    with (dispatch.range_run.hardware_lock(), patch.object(dispatch, "BUS", executable),
          dispatch.bus(model, program.circuit, prefix, wave_size=8) as engine):

        def backend(role, words):
            require(engine.positions + len(program.ports[role].stages) <= binding["charged_positions"],
                    "Live Use exceeded its prepared position charge")
            packet, = program.physical(role, [words], engine)
            return packet

        post, journal, calls = calls_for(door, program, ingress, pose, buttons, backend)
        snapshot, charge = engine.snapshot(), engine.positions
    meta, _, _ = dispatch.physical.read_snapshot(snapshot)
    positions, actions, cursor = [], [], 0
    for call in calls:
        cursor += call["positions"]
        positions.append(cursor - 1)
        actions.append(program.circuit.actions[program.ports[call["role"]].stages[-1]])
    require(meta[:, 0].tolist() == positions and meta[:, 4].tolist() == actions,
            "Stock Use snapshot lost the consumed terminal rows")
    bus_path = prefix.with_suffix(".bus.json")
    complete = feedback_complete(bus_path.read_bytes())
    require(charge == cursor == binding["charged_positions"] == complete["charged_positions"] <= capacity
            and b"using device CUDA0 (NVIDIA GeForce GTX 1080)" in prefix.with_suffix(".stderr.log").read_bytes(),
            "Live Use ledger, GPU or parked text differs")
    physical = artifacts(closure, post, journal, calls, "stock")
    for name, raw in physical.items():
        require(raw == expected[name.replace(".stock.", ".cpu.")], f"Stock Use differs from CPU qualification at {name}")
        save_exact(output / name, raw)
    snapshot_path = prefix.with_suffix(".f16.bin")
    save_exact(snapshot_path, snapshot)
    receipt = {"schema": "e1m4-live-use-stock-v1", "stock_execution_verified": True, "charged_positions": charge,
               "input_state_sha256": binding["input_state_sha256"], "post_use_state_sha256": digest(physical["use-post.stock.json"]),
               "runtime_revision": stock_launcher.REVISION,
               "artifacts_sha256": {name: digest(raw) for name, raw in physical.items()} |
                                   {bus_path.name: digest(bus_path.read_bytes()), snapshot_path.name: digest(snapshot)}}
    save_exact(output / "use.stock.json", encode(receipt))
    return post, receipt
