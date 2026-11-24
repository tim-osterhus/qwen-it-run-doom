"""Qualify and carry the 1078 shotgun-guy packets through a separate stock bus."""

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from runtime import clip_feedback_transport, combat_discharge_stock, combat_route_east_actor
from runtime import combat_route_wall_slide, combat_windup_ticker_stock, interactive_ticker, stock_launcher
from runtime.live_fork import CLIP_TRANSPORT
from runtime.stock_session import digest, encode, event, feedback_complete, read, require, save_exact


DISPLAY = 1078
IMPACT_DISPLAY = 1144
DISPLAYS = (DISPLAY, IMPACT_DISPLAY)
SCHEMA = "e1m4-live-spos-stock-v1"
DONOR_SHA256 = "0139e03b58ba751c3065b68f91d5c8866c93eb2b97a560c17fd111001fcf4ad5"
DONOR_CIRCUIT_SHA256 = "b96abc9738499ff89495b1e79146b2359b3771e1df904af8f31a11a6d30e8f5e"
LARGE_BUS_SHA256 = "3f33dda4e4f21e116e56db16fbbd8c8627077b96c5afffa7f9c4a3720768a7d1"


def build(study, closure):
    packets = combat_route_east_actor.SPosPackets(study)
    return packets, packets.transport(closure.base.STOCK)


def circuit_sha256(program):
    return digest(encode({"rows": program.circuit.rows, "wire": program.wire}))


def checked_transport(closure, display, positions):
    if display == DISPLAY:
        return interactive_ticker.compact_transport(closure, positions)
    require(display == IMPACT_DISPLAY and 0 < positions <= clip_feedback_transport.CAP,
            "Late shotgun guy exceeded its admitted stock transport")
    executable = clip_feedback_transport.checked_bus(CLIP_TRANSPORT, study=closure.HERE.parents[1])
    require(digest(executable.read_bytes()) == LARGE_BUS_SHA256, "Late shotgun guy transport changed")
    return executable, LARGE_BUS_SHA256, clip_feedback_transport.CAP


def cpu_backend(program):
    """Return a recorder for the actual ordered callback, with both FP32 orders checked."""
    calls, position = [], 0

    def invoke(name, words):
        nonlocal position
        port = program.ports[name]
        terminal = program.cpu(name, words)
        require(terminal == program.cpu(name, words, reverse=True), f"SPos {name} CPU accumulation order differs")
        position += len(port.stages)
        calls.append({"role": name, "operands": words.copy(), "terminal": terminal.copy(),
                      "terminal_position": position - 1,
                      "terminal_action": program.circuit.actions[port.stages[-1]]})
        return terminal

    return invoke, calls


def call_ledger(program, calls):
    positions, terminals = 0, []
    for call in calls:
        name = call["role"]
        port = program.ports[name]
        positions += len(port.stages)
        action = program.circuit.actions[port.stages[-1]]
        terminal = call["terminal"]
        require(call["terminal_position"] == positions - 1 and call["terminal_action"] == action
                and set(terminal) == set(port.output) and set(call["operands"]) <= port.names.keys(),
                "SPos call trace does not match the immutable feedback layout")
        terminals.append((positions - 1, action, name, terminal))
    require(positions > 0, "Expected the live 1078 SPosAttack callback")
    return positions, terminals


def load_model(closure, binding, program):
    logical = Path(binding["model"])
    shard_path = logical.with_suffix(".shards.json")
    shards_raw = shard_path.read_bytes()
    require(binding["circuit_sha256"] == circuit_sha256(program)
            and digest(shards_raw) == binding["shards_sha256"], "SPos program or split manifest changed")
    shards = json.loads(shards_raw)
    require(shards["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and shards["shared_sha256"] == combat_discharge_stock.transport.SHARED_SHA
            and shards["original_monolith_sha256"] == binding["virtual_sha256"],
            "SPos split checkpoint changed its stock base or shared language")
    models = closure.base.STOCK.stock_models
    primary = models.resolve(logical, binding["virtual_sha256"])
    assets = (shard_path, *(Path(shards[key]["path"]) for key in ("primary", "language")))
    return primary, {path: models.identity(path) for path in assets}


def export(closure, program, ingress, calls, directory, *, shared_language=None, donor=None, model_directory=None):
    """Bind the carried CPU trace and a content-pinned stock checkpoint."""
    display = ingress["epoch"]
    require(display in DISPLAYS, "SPos transport is outside the admitted attack displays")
    charged, _ = call_ledger(program, calls)
    checked_transport(closure, display, charged)
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    circuit = circuit_sha256(program)
    if donor is not None:
        raw = Path(donor).read_bytes()
        require(digest(raw) == DONOR_SHA256 and circuit == DONOR_CIRCUIT_SHA256,
                "SPos donor does not match the pinned immutable attack program")
        model = json.loads(raw)["model"]
        model_binding = {"model": model["logical"], "shards_sha256": model["shards_sha256"],
                         "virtual_sha256": model["virtual_sha256"], "circuit_sha256": circuit}
    else:
        model_dir = directory if model_directory is None else model_directory.resolve()
        model_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = model_dir / "spos-model.json"
        if manifest_path.is_file():
            model_binding = read(manifest_path)
        else:
            logical = model_dir / "spos.gguf"
            shards_sha256 = combat_route_wall_slide.export_model(program, logical, shared_language)
            shards = read(logical.with_suffix(".shards.json"))
            model_binding = {"model": str(logical), "shards_sha256": shards_sha256,
                             "virtual_sha256": shards["original_monolith_sha256"], "circuit_sha256": circuit}
            save_exact(manifest_path, encode(model_binding))
    load_model(closure, model_binding, program)
    raw = encode(calls)
    cpu_ports = directory / "spos-ports.cpu.json"
    save_exact(cpu_ports, raw)
    return model_binding | {"schema": SCHEMA, "runtime_revision": stock_launcher.REVISION, "display": display,
                            "input_state_sha256": digest(closure.continuation.encode(ingress)),
                            "cpu_ports": str(cpu_ports), "cpu_ports_sha256": digest(raw), "charged_positions": charged}


@contextmanager
def physical_bus(closure, program, ingress, binding, output):
    """Use the parent-held device lock and verify this companion's distinct stock context."""
    expected_path = Path(binding["cpu_ports"])
    cpu_bytes = expected_path.read_bytes()
    display = ingress["epoch"]
    require(display in DISPLAYS and display == binding["display"] and binding["schema"] == SCHEMA
            and binding["runtime_revision"] == stock_launcher.REVISION
            and digest(closure.continuation.encode(ingress)) == binding["input_state_sha256"]
            and digest(cpu_bytes) == binding["cpu_ports_sha256"], "SPos carried input or qualified calls changed")
    expected = json.loads(cpu_bytes)
    charge, terminals = call_ledger(program, expected)
    require(charge == binding["charged_positions"], "SPos CPU charge differs from its bound call trace")
    dispatch = closure.base.STOCK.dispatch
    model, identities = load_model(closure, binding, program)
    executable, executable_pin, capacity = checked_transport(closure, display, charge)
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / "spos-stock"
    bus_path, stderr_path = (prefix.with_suffix(suffix) for suffix in (".bus.json", ".stderr.log"))
    require(not (bus_path.exists() or stderr_path.exists()), "SPos feedback output already exists")
    calls, receipt = [], {}
    pending = iter(expected)
    env = dispatch.environment()
    env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    with ExitStack() as lifetime:
        with patch.multiple(dispatch, BUS=executable, CAP=capacity, environment=lambda: env):
            engine = lifetime.enter_context(dispatch.bus(model, program.circuit, prefix, wave_size=8))

        def invoke(name, words):
            call = next(pending, None)
            require(call is not None and name == call["role"] and words == call["operands"],
                    "SPos physical operands or callback order differ from the carried CPU trace")
            closing = engine.positions + len(program.ports[name].stages)
            require(closing == call["terminal_position"] + 1 <= charge, "SPos companion exceeded its bound position charge")
            terminal, = program.physical(name, [words], engine)
            require(terminal == call["terminal"] and engine.positions == closing,
                    f"SPos physical {name} terminal differs at position {closing - 1}")
            calls.append(call | {"terminal": terminal})
            return terminal

        yield invoke, receipt
        require(next(pending, None) is None and engine.positions == engine.decode_calls == charge,
                "SPos companion did not consume the complete ordered CPU trace")
        snapshot = engine.snapshot()
    require(all(closure.base.STOCK.stock_models.identity(path) == stamp for path, stamp in identities.items()),
            "SPos checkpoint changed during its physical run")
    raw_bus = bus_path.read_bytes()
    complete = feedback_complete(raw_bus)
    stderr_raw = stderr_path.read_bytes()
    require(complete["charged_positions"] == charge and event(raw_bus, "context")["n_ctx"] == capacity
            and b"using device CUDA0 (NVIDIA GeForce GTX 1080)" in stderr_raw,
            "SPos companion device or charged feedback lifecycle differs")
    f16 = combat_windup_ticker_stock.compare_packets(dispatch, program, snapshot, terminals, prefix)
    snapshot_path = prefix.with_suffix(".f16.bin")
    calls_path = output / "spos-ports.stock.json"
    calls_bytes = encode(calls)
    require(calls_bytes == cpu_bytes, "SPos physical call publication differs from the CPU trace")
    save_exact(calls_path, calls_bytes)
    save_exact(snapshot_path, snapshot)
    receipt.update(schema=SCHEMA, runtime_revision=stock_launcher.REVISION, display=display, stock_execution_verified=True,
                   charged_positions=charge, input_state_sha256=binding["input_state_sha256"],
                   circuit_sha256=binding["circuit_sha256"], shards_sha256=binding["shards_sha256"],
                   transport_sha256=executable_pin, bus=bus_path.name, snapshot=snapshot_path.name, calls=calls_path.name,
                   bus_sha256=digest(raw_bus), snapshot_sha256=digest(snapshot), exact_f16_sha256=f16,
                   calls_sha256=digest(calls_bytes), model_sha256=binding["virtual_sha256"],
                   artifacts_sha256={bus_path.name: digest(raw_bus), snapshot_path.name: digest(snapshot),
                                     calls_path.name: digest(calls_bytes), stderr_path.name: digest(stderr_raw),
                                     prefix.with_suffix(".stock.f16.bin").name: f16, prefix.with_suffix(".expected.f16.bin").name: f16})
    save_exact(output / "spos.stock.json", encode(receipt))


def audited_charge(output, display, tick_receipt):
    """Reconstruct the companion charge from its retained raw feedback receipt."""
    field = "spos_receipt_sha256"
    require((field in tick_receipt) == (display in DISPLAYS), "Missing or misplaced SPos companion receipt")
    if display not in DISPLAYS:
        return 0
    receipt_raw = (output / "spos.stock.json").read_bytes()
    require(digest(receipt_raw) == tick_receipt[field], "SPos companion receipt changed")
    receipt = json.loads(receipt_raw)
    capacity, transport = ((2048, interactive_ticker.COMPACT_BUS_SHA256) if display == DISPLAY
                           else (clip_feedback_transport.CAP, LARGE_BUS_SHA256))
    require(receipt["schema"] == SCHEMA and receipt["display"] == display and receipt["stock_execution_verified"] is True
            and receipt["runtime_revision"] == stock_launcher.REVISION
            and receipt["transport_sha256"] == transport
            and receipt["input_state_sha256"] == digest((output / "pre.json").read_bytes())
            and (receipt["bus"], receipt["snapshot"], receipt["calls"]) ==
                ("spos-stock.bus.json", "spos-stock.f16.bin", "spos-ports.stock.json"),
            "SPos companion receipt does not bind the admitted ticker and runtime")
    names = {"spos-stock.bus.json", "spos-stock.f16.bin", "spos-ports.stock.json", "spos-stock.stderr.log",
             "spos-stock.stock.f16.bin", "spos-stock.expected.f16.bin"}
    artifacts = receipt["artifacts_sha256"]
    require(artifacts.keys() == names, "SPos companion artifact names differ")
    raw = {name: (output / name).read_bytes() for name in names}
    require(all(digest(data) == artifacts[name] for name, data in raw.items())
            and artifacts[receipt["bus"]] == receipt["bus_sha256"]
            and artifacts[receipt["snapshot"]] == receipt["snapshot_sha256"]
            and artifacts[receipt["calls"]] == receipt["calls_sha256"]
            and artifacts["spos-stock.stock.f16.bin"] == artifacts["spos-stock.expected.f16.bin"] == receipt["exact_f16_sha256"],
            "SPos companion raw artifacts or F16 equality changed")
    require(b"using device CUDA0 (NVIDIA GeForce GTX 1080)" in raw["spos-stock.stderr.log"], "SPos companion device differs")
    bus = raw[receipt["bus"]]
    complete = feedback_complete(bus)
    require(event(bus, "context")["n_ctx"] == capacity
            and 0 < complete["charged_positions"] == receipt["charged_positions"] <= capacity,
            "SPos companion context or charge differs from its raw bus")
    return complete["charged_positions"]
