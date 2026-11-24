"""Compile and bind stock E1M4 plane rays and their span writer."""

import argparse
from collections import Counter
from importlib import import_module
from inspect import getsource
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace
from unittest.mock import patch

from runtime import interactive_planes, interactive_ticker, stock_launcher
from runtime.combat_discharge_stock import GPU, pinned_model
from runtime.combat_weapon_stock import SHARED_SHA
from runtime.stock_session import digest, encode, read, require, save_exact
from verify_evidence import canonical_draw


SCHEMA = "e1m4-route-south-planes-stock-v1"
SOURCE_BUILD_SHA256 = "b61c85e953b49f6428d2b4c3f2fdd59bdae093ab39bd66bf7673eafac94a82bc"
RAY_DOMAIN = {"YAW_LO": 6144, "YAW_HI": 6208, "MAX_GAP": 0xA00000}
EAST_DOMAIN = {"YAW_LO": 0, "YAW_HI": 0, "MAX_GAP": 0xA00000}
WEST_DOMAIN = {"YAW_LO": 4096, "YAW_HI": 4096, "MAX_GAP": 0xA00000}
NORTH_DOMAIN = {"YAW_LO": 2048, "YAW_HI": 2048, "MAX_GAP": 0xA00000}
CALIBRATION_DOMAINS = {1052: EAST_DOMAIN, 1073: WEST_DOMAIN, 1100: NORTH_DOMAIN}
PLANE_PATHS = {"floor", "ceiling", "sky"}
CHECKPOINT = "plane-south.gguf"
MANIFEST = "south-planes.json"


def route_builder(rays, domain):
    """Adapt the pinned ray builder's signed formulas without altering its phases or ABI."""
    source = getsource(rays.build)
    require(digest(source.encode("utf-8")) == SOURCE_BUILD_SHA256, "The pinned stock ray builder changed")
    if domain == WEST_DOMAIN:
        return rays.build
    positive_sine = domain in (EAST_DOMAIN, NORTH_DOMAIN)
    positive_cosine = domain != NORTH_DOMAIN
    ratio_sign = {
        (True, True): "1",
        (True, False): '1 if axis == "x" else -1',
        (False, True): '-1 if axis == "x" else 1',
    }[positive_sine, positive_cosine]
    changes = (
        ("-angles.sine[yaw]", "angles.sine[yaw]" if positive_sine else "-angles.sine[yaw]"),
        ("-angles.sine[yaw + 2048]", "angles.sine[yaw + 2048]" if positive_cosine else "-angles.sine[yaw + 2048]"),
        ('            c.linear("ratio_correct", {estimate: -1}, {step: 1})',
         f'            sign = {ratio_sign}\n'
         '            c.linear("ratio_correct", {estimate: sign}, {step: 1})'),
        ('c.step("ratio_correct", {rem: -1}, 1, {step: 1})',
         'c.step("ratio_correct", {rem: -1}, 1, {step: -sign})'),
        ('c.step("ratio_correct", {rem: 1, den: -1}, 0, {step: -1})',
         'c.step("ratio_correct", {rem: 1, den: -1}, 0, {step: sign})'),
    )
    if positive_cosine:
        # Positive cosine makes the X offset unsigned.
        changes += (('            low = n(f"origin_{axis}_low")',
                     '            if axis == "x":\n'
                     '                for k, value in enumerate(digits[2:]):\n'
                     '                    c.linear("result", {value: 1}, {n(f"offset_{axis}{k}"): 1})\n'
                     '                continue\n'
                     '            low = n(f"origin_{axis}_low")'),)
    if positive_sine:
        # For positive sine, negate the integer part of the product. Its
        # fractional bytes cannot borrow into the signed result.
        changes += (
            ('terms = {byte: 1 for byte in digits[2:k+2]} | {low: 1}',
             'terms = {byte: -1 for byte in digits[2:k+2]}'),
            ('c.step("offset_zero", terms, 255*k+1, {carry: 1})',
             'c.step("offset_zero", terms, 0, {carry: 1})'),
            ('polarity = -1 if axis == "x" else 1', 'polarity = -1'),
            ('255 if axis == "x" else 0', '255'),
        )
    for before, after in changes:
        require(source.count(before) == 1, "The pinned ray formula moved")
        source = source.replace(before, after)
    namespace = vars(rays) | domain
    exec(compile(source, "<route-plane-ray-builder>", "exec"), namespace)
    return namespace["build"]


def compile_planes(study, domain=RAY_DOMAIN):
    require(domain in (RAY_DOMAIN, EAST_DOMAIN, WEST_DOMAIN, NORTH_DOMAIN), "Route plane yaw domain is unqualified")
    delivery = interactive_planes.load_delivery(study)
    rays, plane = delivery.rays, delivery.p
    for path, expected in delivery.IMMUTABLE.items():
        require(delivery.w.file_sha(path) == expected, f"Stock plane asset changed at {path.name}")
    angles = plane.opaque.Angles(plane.SOURCE, Counter())
    assets = plane.Assets(plane.SOURCE, plane.WAD, plane.SUPPORT)
    flat_base = assets.lump_ids["F_START"] + 1
    ray_build = route_builder(rays, domain)
    with patch.multiple(rays, build=ray_build, **domain):
        serial = {name: delivery.build(name, angles, flat_base) for name in ("rays", "writer")}
    linked, programs = delivery.share_ray_writer(serial)
    return SimpleNamespace(delivery=delivery, angles=angles, serial=serial, linked=linked, programs=programs, domain=domain)


def input_scene(compiled, state):
    scene = interactive_planes.scene_for(compiled.delivery, state, compiled.angles)
    scene.extralight = state["player"].get("extralight", 0)
    return scene


def check_yaw(compiled, scene):
    yaw = scene.angle >> compiled.delivery.p.FINE_SHIFT
    require(compiled.domain["YAW_LO"] <= yaw <= compiled.domain["YAW_HI"], "Camera left the bound plane yaw band")


def check_spans(compiled, scene):
    rays = compiled.delivery.rays
    require(all(abs(height - scene.z) <= compiled.domain["MAX_GAP"] and 2 <= abs(y - rays.CY) <= rays.MAX_ROW_DISTANCE
                for y, _, _, height, _, _ in scene.commands if height is not None),
            "Live plane span exceeds the south ray program's admitted gap or row")


def source_spans(compiled, state):
    scene = input_scene(compiled, state)
    check_yaw(compiled, scene)
    scene.walk(len(scene.map.nodes) - 1)
    scene.draw_planes()
    check_spans(compiled, scene)
    return scene


def prove(compiled, state, expected, output):
    delivery = compiled.delivery
    rays = delivery.rays
    scene = source_spans(compiled, state)
    with patch.multiple(rays, **compiled.domain):
        arithmetic = rays.check_arithmetic(compiled.serial["rays"].circuit, compiled.angles)
    records = {}
    draws, ray_capture, _, writer_capture, _, _ = delivery.combined_stage(compiled.programs, scene, None, output, records)
    factors, _ = delivery.ray_results(scene, list(delivery.ray_input(scene)), ray_capture.values, {})
    require(factors == delivery.p.projection_tensor(scene), "South plane factors differ from exact fixed point")
    require([canonical_draw(row) for row in draws] == [canonical_draw(row) for row in expected],
            "South plane descriptors differ from live source spans")
    return {"frame": state["frame"], "arithmetic": arithmetic, "ordered_plane_descriptors": len(draws),
            "exact_ray_keys": len(factors), "positions": {"rays": ray_capture.positions, "writer": writer_capture.positions},
            "f16_sha256": {"rays": digest(ray_capture.values.tobytes()), "writer": digest(writer_capture.values.tobytes())}}


def export(study, shared, ticker, output, *, calibration=None):
    from runtime import combat_route_live_render as route

    if calibration is None:
        proof = read(ticker / "stock.verified.json")
        post, _, post_pin = route.published_ticker(ticker, 1024, proof["prior_physical_ticker_sha256"])
        domain = RAY_DOMAIN
    else:
        raw = calibration.read_bytes()
        post, post_pin = json.loads(raw), digest(raw)
        require(post["frame"] == post["epoch"] and post["frame"] in CALIBRATION_DOMAINS,
                "Plane calibration requires an admitted route pose")
        domain = CALIBRATION_DOMAINS[post["frame"]]
    output.mkdir(parents=True)
    compiled = compile_planes(study, domain)
    draw = route.renderer.load_draw(study)
    state, opaque, _ = route.draw_inputs(draw, post)
    cpu = prove(compiled, state, [row for row in opaque if row["path"] in PLANE_PATHS], output)
    save_exact(output / "south-planes.cpu.json", encode(cpu | {"poststate_sha256": post_pin}))

    api = compiled.delivery.stock_api()
    base, _ = pinned_model(api)
    models = import_module("stock_models")
    shared, logical = shared.resolve(strict=True), (output / CHECKPOINT).resolve()
    require(logical.drive.lower() == shared.drive.lower(), "Use the stock language shard's volume")
    with patch.object(models, "SHARED", shared):
        shard = models.build_split(logical, compiled.linked.weights(), original=base,
                                   draft_count=compiled.linked.stats["draft_count"])
    require(shard["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256
            and shard["shared_sha256"] == SHARED_SHA, "South planes used a different base Bonsai language")
    pin = shard["original_monolith_sha256"]
    models.resolve(logical, pin)
    manifest = {"schema": SCHEMA, "runtime_revision": stock_launcher.REVISION, "domain": domain,
                "layout": compiled.linked.stats, "checkpoint_sha256": pin,
                "shards_sha256": digest(logical.with_suffix(".shards.json").read_bytes()),
                "cpu_sha256": digest((output / "south-planes.cpu.json").read_bytes()),
                "hardware_execution_verified": False}
    save_exact(output / MANIFEST, encode(manifest))
    return manifest


def prepare(study, manifest_path):
    """Bind the compiled program and its split checkpoint before release."""
    manifest_path = manifest_path.resolve(strict=True)
    manifest = read(manifest_path)
    compiled = compile_planes(study, manifest["domain"])
    logical = manifest_path.with_name(CHECKPOINT)
    shards_path = logical.with_suffix(".shards.json")
    require(manifest["schema"] == SCHEMA and manifest["runtime_revision"] == stock_launcher.REVISION
            and encode(manifest["layout"]) == encode(compiled.linked.stats)
            and manifest["shards_sha256"] == digest(shards_path.read_bytes())
            and manifest["cpu_sha256"] == digest(manifest_path.with_name("south-planes.cpu.json").read_bytes()),
            "South plane manifest changed or uses a different compiled layout")
    compiled.api = compiled.delivery.stock_api()
    pinned_model(compiled.api)
    models = import_module("stock_models")
    shard = read(shards_path)
    require(shard["verified_base_sha256"] == stock_launcher.BASE_CHECKPOINT_SHA256 and shard["shared_sha256"] == SHARED_SHA,
            "South plane split checkpoint uses a different base Bonsai language")
    compiled.model = models.resolve(logical, manifest["checkpoint_sha256"])
    compiled.identity = models.identity
    compiled.stamps = {Path(shard[role]["path"]): models.identity(Path(shard[role]["path"]))
                       for role in ("primary", "language")}
    return compiled


def produce(prepared, state, output, *, scene=None):
    """Publish stock plane descriptors from fresh host-scheduled spans."""
    output.mkdir()
    if scene is None:
        scene = source_spans(prepared, state)
    else:
        camera = state["player"]
        require((scene.x, scene.y, scene.z, scene.angle, scene.fixed_colormap, scene.extralight) ==
                (*(camera[key] for key in ("x", "y", "viewz", "angle", "fixedcolormap")), camera.get("extralight", 0)),
                "Scheduled stock plane spans belong to another ticker camera")
        check_yaw(prepared, scene)
        check_spans(prepared, scene)
    api, delivery = prepared.api, prepared.delivery
    require(all(prepared.identity(path) == stamp for path, stamp in prepared.stamps.items()),
            "Prepared south plane checkpoint changed")
    records = {}
    prefix = output / delivery.joined.LAYER
    if not scene.commands:
        draws = []
        report = {"frame": state["frame"], "positions": {"plane_rays": 0, "plane_writer": 0},
                  "seconds": 0, "no_plane_spans": True, "scope": "Live visibility yielded zero plane spans"}
        save_exact(output / "draws.json", encode(draws))
        save_exact(output / "planes.stock.json", encode(report))
        return draws, report
    with api.range_run.hardware_lock():
        if any(height is not None for _, _, _, height, _, _ in scene.commands):
            draws, rays, _, writer, _, seconds = delivery.combined_stage(
                prepared.programs, scene, prepared.model, output, records)
        else:
            program = prepared.programs["writer"]
            start = delivery.perf_counter()
            with api.bus(prepared.model, program.circuit, prefix, wave_size=32) as engine:
                run = delivery.Runner(program, engine)
                run.accept_many(delivery.p.batch_inputs(scene, {}))
                values, writer = run.retained()
                draws = [row for packet in values for row in delivery.p.decode_packet(packet[3])]
                seconds = delivery.perf_counter() - start
            rays = None
    bus = prefix.with_suffix(".bus.json")
    receipt = api.receipt(bus)
    positions = {"plane_rays": rays.positions if rays is not None else 0, "plane_writer": writer.positions}
    require(receipt["complete"]["charged_positions"] == sum(positions.values())
            and receipt["complete"]["parked_text_unchanged"]
            and f"using device CUDA0 ({GPU})".encode() in prefix.with_suffix(".stderr.log").read_bytes(),
            "South plane device or position charge differs")
    stages = {"writer": writer.archive(output / "writer")}
    if rays is not None:
        stages["rays"] = rays.archive(output / "rays")
    report = {"frame": state["frame"], "positions": positions, "seconds": seconds, "bus_sha256": digest(bus.read_bytes()),
              "stages": stages, "scope": "Host span closure scheduling followed by physical stock plane packets"}
    save_exact(output / "draws.json", encode(draws))
    save_exact(output / "planes.stock.json", encode(report))
    return draws, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "shared", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ticker", type=Path)
    source.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    platform.uname()
    sys.addaudithook(interactive_ticker.forbid_processes)
    report = export(args.study, args.shared, args.ticker, args.output, calibration=args.calibration)
    print(f"Exported {report['layout']['ffn_rows']} route plane rows to {args.output / MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
