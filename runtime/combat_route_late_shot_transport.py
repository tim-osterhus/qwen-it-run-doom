"""Carry the late E1M4 player psprites and discharge through the linked shotgun bus."""

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from runtime import combat_discharge_stock, combat_linked_shot_stock, interactive_ticker, stock_launcher
from runtime.stock_session import digest, encode, event, feedback_complete, require, save_exact


FRAMES = range(1140, 1150)
DISCHARGE = 1143
SCHEMA = "e1m4-late-player-shot-stock-v1"
CIRCUIT_SHA256 = "f8df4e19ba4bcf3610d8294240621b77e40c3562f56fac7654d59d57a4b6df54"
MODEL_SHA256 = "109278a4d112dc1cd263ac780288c6a890bcad149c9b6ae80561f8c2ddd3e3ee"
PRIMARY_SHA256 = "fd3da4f76e8c3226f6e9090297341376adb84e29954ebcfeab9b96c27be1ba6b"
PREFIX = "late-shot-stock"
CALLS = "late-shot-ports.stock.json"
RECEIPT = "late-shot.stock.json"


def build(study):
    return combat_linked_shot_stock.LinkedShot(study)


def cpu_backend(linked):
    """Record the actual call order and full-bank F16 in both accumulation orders."""
    calls, tested = [], {}

    def invoke(role, operands):
        key = role, encode(operands)
        if key not in tested:
            forward, reverse = (linked.cpu(role, operands, order, all_rows=True) for order in (False, True))
            row = forward.tobytes()
            require(row == reverse.tobytes(), f"Late shotgun {role} differs by CPU accumulation order")
            tested[key] = row
        row = tested[key]
        terminal = linked.roles[role].decode(np.frombuffer(row, dtype="<f2"))
        stage = linked.path(role, operands)
        position = (calls[-1]["terminal_position"] + 1 if calls else 0) + len(stage) - 1
        calls.append({"role": role, "operands": operands.copy(), "positions": len(stage),
                      "entry_sha256": digest(linked.entry(role, operands).tobytes()),
                      "terminal_position": position, "terminal_action": linked.circuit.actions[stage[-1]],
                      "terminal": terminal.copy(), "terminal_f16": row.hex(), "terminal_sha256": digest(row)})
        return terminal

    return invoke, calls


def call_ledger(linked, display, calls):
    """Check canonical weapon-only and discharge call shapes, then pack retained rows."""
    require(display in FRAMES and calls and calls[0]["role"] == "weapon", "Late shotgun needs its live weapon entry")
    roles = {call["role"] for call in calls[1:]}
    fired = display == DISCHARGE
    require(calls[0]["terminal"]["discharge"] == int(fired) and
            roles == ({"ray", "fraction", "order", "hit"} if fired else set()),
            "Late shotgun call ledger differs from the admitted psprite transition")
    width = linked.port.stock.HEAD
    rows = np.zeros((len(calls), 4, width), dtype="<f2")
    positions, metadata = 0, []
    for index, call in enumerate(calls):
        role, operands = call["role"], call["operands"]
        stages = linked.path(role, operands)
        positions += len(stages)
        action = linked.circuit.actions[stages[-1]]
        raw = bytes.fromhex(call["terminal_f16"])
        require(len(raw) == width * 2 and call["terminal_sha256"] == digest(raw)
                and call["entry_sha256"] == digest(linked.entry(role, operands).tobytes())
                and (call["positions"], call["terminal_position"], call["terminal_action"])
                == (len(stages), positions - 1, action),
                "Late shotgun operand, charge or F16 terminal changed")
        packet = np.frombuffer(raw, dtype="<f2")
        require(linked.roles[role].decode(packet) == call["terminal"], "Late shotgun terminal words differ from F16")
        group = linked.specs[role]["request"]["group"]
        rows[index, group] = packet
        metadata.append([positions - 1, action])
    return positions, metadata, rows


def _model_binding(linked, logical):
    manifest = logical.with_suffix(".shards.json").read_bytes()
    shards = json.loads(manifest)
    require(linked.abi()["row_sha256"] == CIRCUIT_SHA256
            and shards["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and shards["shared_sha256"] == combat_discharge_stock.transport.SHARED_SHA
            and shards["original_monolith_sha256"] == MODEL_SHA256
            and shards["primary"]["sha256"] == PRIMARY_SHA256,
            "Late shotgun split differs from the pinned linked circuit or Bonsai shards")
    return {"model": str(logical), "shards_sha256": digest(manifest), "virtual_sha256": MODEL_SHA256,
            "circuit_sha256": CIRCUIT_SHA256}, shards


def _load_model(closure, linked, binding):
    logical = Path(binding["model"])
    actual, shards = _model_binding(linked, logical)
    require(all(binding[key] == value for key, value in actual.items()), "Late shotgun checkpoint binding changed")
    models = closure.base.STOCK.stock_models
    primary = models.resolve(logical, MODEL_SHA256)
    manifest = logical.with_suffix(".shards.json")
    paths = (manifest, *(Path(shards[key]["path"]) for key in ("primary", "language")))
    return primary, {path: models.identity(path) for path in paths}


def export_model(linked, directory, *, shared_language=None):
    """Export one reusable split or bind the already retained immutable split."""
    from importlib import import_module

    require(linked.abi()["row_sha256"] == CIRCUIT_SHA256, "Late shotgun circuit differs from the admitted linked graph")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    logical = directory / "late-shot.gguf"
    if not logical.with_suffix(".shards.json").is_file():
        api, models = (import_module(module) for module in ("stock_dispatch", "stock_models"))
        base, shared = combat_discharge_stock.pinned_model(api)
        with patch.object(models, "SHARED", shared if shared_language is None else shared_language):
            models.build_split(logical, linked.weights(), original=base, draft_count=linked.abi()["draft_count"])
    binding, _ = _model_binding(linked, logical)
    return binding


def export(closure, linked, ingress, calls, directory, *, shared_language=None, shared_model=None):
    charge, _, rows = call_ledger(linked, ingress["epoch"], calls)
    interactive_ticker.compact_transport(closure, charge)
    model = (export_model(linked, directory, shared_language=shared_language) if shared_model is None else shared_model)
    _load_model(closure, linked, model)
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cpu_ports = directory / "late-shot-ports.cpu.json"
    cpu_f16 = directory / "late-shot-expected.cpu.f16.bin"
    calls_raw, f16_raw = encode(calls), rows.tobytes()
    save_exact(cpu_ports, calls_raw)
    save_exact(cpu_f16, f16_raw)
    return model | {"schema": SCHEMA, "runtime_revision": stock_launcher.REVISION, "display": ingress["epoch"],
                    "input_state_sha256": digest(closure.continuation.encode(ingress)),
                    "cpu_ports": str(cpu_ports), "cpu_ports_sha256": digest(calls_raw), "charged_positions": charge,
                    "cpu_f16": str(cpu_f16), "cpu_f16_sha256": digest(f16_raw)}


def compare_cache(meta, actual, metadata, expected):
    require(meta[:, (0, 4)].tolist() == metadata, "Late shotgun retained terminal position or action differs")
    require(actual.shape == expected.shape and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes(),
            "Late shotgun retained F16 rows differ from CPU")


@contextmanager
def physical_bus(closure, linked, ingress, binding, output):
    """Yield an ordered invoker using the caller's device lock and fresh context."""
    cpu_raw = Path(binding["cpu_ports"]).read_bytes()
    expected = json.loads(cpu_raw)
    display = ingress["epoch"]
    charge, metadata, f16 = call_ledger(linked, display, expected)
    f16_raw = f16.tobytes()
    require(binding["schema"] == SCHEMA and binding["display"] == display and binding["charged_positions"] == charge
            and binding["runtime_revision"] == stock_launcher.REVISION
            and binding["input_state_sha256"] == digest(closure.continuation.encode(ingress))
            and binding["cpu_ports_sha256"] == digest(cpu_raw)
            and Path(binding["cpu_f16"]).read_bytes() == f16_raw and binding["cpu_f16_sha256"] == digest(f16_raw),
            "Late shotgun live ingress, charge or qualified CPU transcript changed")
    dispatch = closure.base.STOCK.dispatch
    model, identities = _load_model(closure, linked, binding)
    executable, executable_pin, capacity = interactive_ticker.compact_transport(closure, charge)
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / PREFIX
    bus_path, stderr_path = (prefix.with_suffix(suffix) for suffix in (".bus.json", ".stderr.log"))
    require(not (bus_path.exists() or stderr_path.exists()), "Late shotgun feedback output already exists")
    calls, receipt = [], {}
    env = dispatch.environment()
    env.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    with ExitStack() as lifetime:
        with patch.multiple(dispatch, BUS=executable, environment=lambda: env):
            engine = lifetime.enter_context(dispatch.bus(model, linked.circuit, prefix, wave_size=1))

        def invoke(role, operands):
            index = len(calls)
            require(index < len(expected), "Late shotgun physical run requested an unqualified operand")
            call = expected[index]
            require(role == call["role"] and operands == call["operands"],
                    "Late shotgun physical operands or callback order differ from CPU")
            stages = linked.path(role, operands)
            raw = linked.entry(role, operands)
            require(digest(raw.tobytes()) == call["entry_sha256"]
                    and engine.positions + len(stages) == call["terminal_position"] + 1 <= charge,
                    "Late shotgun live encoded operand or remaining charge differs")
            for phase, following in zip(stages, (*stages[1:], stages[-1]), strict=True):
                (winner, raw), = engine.wave([(phase, raw, phase == stages[-1])])
                require(winner == following and np.isfinite(raw).all(),
                        f"Late shotgun physical {phase} selected an unexpected action")
            meta, _, values = dispatch.physical.read_snapshot(engine.snapshot())
            require(engine.positions == call["terminal_position"] + 1 and len(meta) == index + 1,
                    "Late shotgun physical feedback retained a stale terminal")
            compare_cache(meta[-1:], values[-1:], metadata[index:index + 1], f16[index:index + 1])
            group = linked.specs[role]["request"]["group"]
            terminal = linked.roles[role].decode(values[-1, group])
            require(terminal == call["terminal"], "Late shotgun physical terminal differs")
            calls.append(call | {"terminal": terminal})
            return terminal

        yield invoke, receipt
        require(len(calls) == len(expected) and engine.positions == engine.decode_calls == charge,
                "Late shotgun companion did not consume its complete ordered transcript")
        snapshot = engine.snapshot()
        meta, _, actual = dispatch.physical.read_snapshot(snapshot)
        compare_cache(meta, actual, metadata, f16)

    require(all(closure.base.STOCK.stock_models.identity(path) == stamp for path, stamp in identities.items()),
            "Late shotgun checkpoint changed during the physical run")
    raw_bus, stderr_raw = bus_path.read_bytes(), stderr_path.read_bytes()
    complete = feedback_complete(raw_bus)
    require(complete["charged_positions"] == charge and event(raw_bus, "context")["n_ctx"] == capacity
            and f"using device CUDA0 ({combat_discharge_stock.GPU})".encode() in stderr_raw,
            "Late shotgun companion device or charged feedback lifecycle differs")
    calls_raw = encode(calls)
    require(calls_raw == cpu_raw, "Late shotgun physical call publication differs from its sealed CPU transcript")
    artifacts = {bus_path.name: raw_bus, stderr_path.name: stderr_raw, CALLS: calls_raw,
                 prefix.with_suffix(".f16.bin").name: snapshot,
                 prefix.with_suffix(".stock.f16.bin").name: actual.tobytes(),
                 prefix.with_suffix(".expected.f16.bin").name: f16_raw}
    for name, raw in artifacts.items():
        save_exact(output / name, raw)
    receipt.update(schema=SCHEMA, runtime_revision=stock_launcher.REVISION, display=display,
                   stock_execution_verified=True, charged_positions=charge,
                   input_state_sha256=binding["input_state_sha256"], circuit_sha256=CIRCUIT_SHA256,
                   shards_sha256=binding["shards_sha256"], model_sha256=MODEL_SHA256,
                   transport_sha256=executable_pin, calls_sha256=digest(calls_raw), exact_f16_sha256=digest(f16_raw),
                   artifacts_sha256={name: digest(raw) for name, raw in artifacts.items()})
    save_exact(output / RECEIPT, encode(receipt))


def audited_charge(output, display, tick_receipt):
    """Recover the physical companion charge from its retained raw artifacts."""
    field = "late_shot_receipt_sha256"
    require((field in tick_receipt) == (display in FRAMES), "Missing or misplaced late shotgun companion receipt")
    if display not in FRAMES:
        return 0
    raw = (output / RECEIPT).read_bytes()
    require(digest(raw) == tick_receipt[field], "Late shotgun companion receipt changed")
    receipt = json.loads(raw)
    require(receipt["schema"] == SCHEMA and receipt["display"] == display and receipt["stock_execution_verified"] is True
            and receipt["runtime_revision"] == stock_launcher.REVISION and receipt["circuit_sha256"] == CIRCUIT_SHA256
            and receipt["model_sha256"] == MODEL_SHA256 and receipt["transport_sha256"] == interactive_ticker.COMPACT_BUS_SHA256
            and receipt["input_state_sha256"] == digest((output / "pre.json").read_bytes()),
            "Late shotgun companion receipt does not bind the admitted ticker and runtime")
    bus_name = f"{PREFIX}.bus.json"
    log_name = f"{PREFIX}.stderr.log"
    exact_names = (f"{PREFIX}.expected.f16.bin", f"{PREFIX}.stock.f16.bin")
    artifacts = receipt["artifacts_sha256"]
    names = {bus_name, log_name, CALLS, f"{PREFIX}.f16.bin", *exact_names}
    require(artifacts.keys() == names and all(artifacts[name] == receipt["exact_f16_sha256"] for name in exact_names)
            and artifacts[CALLS] == receipt["calls_sha256"], "Late shotgun companion artifact ledger differs")
    raw_artifacts = {name: (output / name).read_bytes() for name in names}
    require(all(digest(data) == artifacts[name] for name, data in raw_artifacts.items())
            and f"using device CUDA0 ({combat_discharge_stock.GPU})".encode() in raw_artifacts[log_name],
            "Late shotgun companion raw artifacts or device differ")
    bus = raw_artifacts[bus_name]
    charge = feedback_complete(bus)["charged_positions"]
    calls = json.loads(raw_artifacts[CALLS])
    require(event(bus, "context")["n_ctx"] == 2048 and charge == receipt["charged_positions"]
            and charge == sum(call["positions"] for call in calls) == calls[-1]["terminal_position"] + 1,
            "Late shotgun companion context or charge differs from its raw bus")
    return charge
