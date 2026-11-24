"""Compile and bind stock E1M4 plane rays and their span writer."""

import argparse
from collections import Counter
from importlib import import_module
from inspect import getsource
import json
from pathlib import Path
import platform
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

from runtime import combat_route_hud, interactive_planes, interactive_ticker, stock_launcher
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
NORTH_APPROACH_DOMAIN = NORTH_DOMAIN | {"MAX_GAP": 0xB00000}
NORTH_LIFT_DOMAIN = NORTH_DOMAIN | {"MAX_GAP": 0x12FFFFF, "MAX_NEAR_GAP": 0x7FFFFF}
SOUTH_RETURN_DOMAIN = {"YAW_LO": 6144, "YAW_HI": 6144, "MAX_GAP": 0xC00000, "MAX_NEAR_GAP": 0x7FFFF}
SOUTH_PROJECTILE_DOMAIN = SOUTH_RETURN_DOMAIN | {"MAX_GAP": 0xF00000}
CALIBRATION_DOMAINS = {1052: EAST_DOMAIN, 1073: WEST_DOMAIN, 1100: NORTH_DOMAIN,
                       1102: NORTH_APPROACH_DOMAIN, 1104: NORTH_LIFT_DOMAIN, 1127: SOUTH_RETURN_DOMAIN,
                       1136: SOUTH_PROJECTILE_DOMAIN}
PLANE_PATHS = {"floor", "ceiling", "sky"}
CHECKPOINT = "plane-south.gguf"
MANIFEST = "south-planes.json"


def wide_layout(rays):
    entry = ("yaw", "camera_z_lo", "camera_z_hi",
             *(rays.field(i, key) for i in range(rays.LANES) for key in ("plane_z_lo", "plane_z_hi", "y")))
    stages = (rays.HEAD[0], "gap_sign", *rays.HEAD[1:-1], "gap_split", rays.HEAD[-1], *rays.STAGES[len(rays.HEAD):])
    split = stages.index("height_products_digits")
    stages = (*stages[:split], "height_products_round7", "height_products_carry7", *stages[split:])
    return {"ENTRY": entry, "STAGES": stages}


def split_ratio_source(source, bits, *, negative_x=False):
    """Divide a split X numerator and restore its signed leading quotient."""
    old_select = '''            c.linear("ratio_select", {byte: 256**i for i, byte in enumerate(top)}, {high_word: 1})'''
    if bits == 23:
        x_select = '''                split = n("numerator_split")
                c.step("height_products_digits", {top[2]: 1}, 128, {split: 1})
                lower = {byte: 256**i for i, byte in enumerate(top[:3])}
                c.linear("ratio_select", lower | {split: -base}, {high_word: 1})
                c.linear("ratio_select", {top[3]: 2, split: 1}, {upper_word: 1})'''
    else:
        x_select = '''                c.linear("ratio_select", {byte: 256**i for i, byte in enumerate(top[:3])}, {high_word: 1})
                c.linear("ratio_select", {top[3]: 1}, {upper_word: 1})'''
    select = f'''            upper_word = n(f"upper_word_{{axis}}")
            adjustment = n(f"remainder_adjustment_{{axis}}")
            base = 1 << {bits}
            if axis == "x":
{x_select}
            else:
                c.linear("ratio_select", {{byte: 256**i for i, byte in enumerate(top)}}, {{high_word: 1}})'''
    old_round = '''                c.linear("ratio_round", {high_word: float(np.float32(1 / d))}, {biased: 1}, when=flag)'''
    rounding = '''                reciprocal = float(np.float32(1 / d))
                terms = {high_word: reciprocal}
                if axis == "x":
                    # Carry the leading digit's remainder into the low division before adding its quotient.
                    lead, remainder = divmod(base, d)
                    if remainder:
                        terms[upper_word] = float(np.float32(remainder * reciprocal))
                        c.linear("ratio_round", {upper_word: remainder}, {adjustment: 1}, when=flag)
                    c.linear("ratio_correct", {upper_word: lead}, {n(f"step_{axis}"): 1}, when=flag)
                c.linear("ratio_round", terms, {biased: 1}, when=flag)'''
    if negative_x:
        rounding = rounding.replace("{upper_word: lead}", "{upper_word: -lead}")
    changes = (
        ("value * MAX_GAP * ratio >> 32 < 1 << 24", "(value * MAX_GAP * ratio >> 32) // 2 < 1 << 24"),
        (old_select, select),
        (old_round, rounding),
        ('''            c.linear("ratio_remainder", {high_word: 1, n(f"ratio_product_{axis}"): -1}, {rem: 1})''',
         '''            residue = {high_word: 1, n(f"ratio_product_{axis}"): -1}
            if axis == "x":
                residue[adjustment] = 1
            c.linear("ratio_remainder", residue, {rem: 1})'''),
    )
    for before, after in changes:
        require(source.count(before) == 1, "The pinned split ray formula moved")
        source = source.replace(before, after)
    return source


def wide_north_source(source):
    """Keep the signed height subtraction and wider quotient exact in FP32 limbs."""
    old_gap = '''        h, y = n("plane_z"), n("y")
        signed_gap, gap, below, den = map(n, ("signed_gap", "gap", "below", "den"))
        c.linear("entry", {h: 1, "camera_z": -1}, {signed_gap: 1})
        c.step("entry", {h: -1, "camera_z": 1}, 1, {below: 1})
        c.invariant("entry", {h: 1, "camera_z": -1}, -MAX_GAP, MAX_GAP)'''
    gap = '''        hlo, hhi, y = n("plane_z_lo"), n("plane_z_hi"), n("y")
        slo, shi, lo, hi = map(n, ("gap_signed_lo", "gap_signed_hi", "gap_lo", "gap_hi"))
        sign_hi, den = map(n, ("gap_sign_hi", "den"))
        c.linear("entry", {hlo: 1, "camera_z_lo": -1}, {slo: 1})
        c.linear("entry", {hhi: 1, "camera_z_hi": -1}, {shi: 1})
        c.step("entry", {hhi: -1, "camera_z_hi": 1}, 1, {sign_hi: -1})
        c.step("entry", {hhi: 1, "camera_z_hi": -1}, 1, {sign_hi: 1})'''
    old_digits = '''        mid, high = n("height_mid"), n("height_high")
        for divisor, dest in ((256, mid), (65536, high)):
            floor_nearest(c, "gap_round", "gap_unbias", "gap_correct", {gap: 1}, divisor, dest)
        height = [n(f"height{i}") for i in range(3)]
        for src, out in (({gap: 1, mid: -256}, height[0]), ({mid: 1, high: -256}, height[1]), ({high: 1}, height[2])):
            c.linear("gap_digits", src, {out: 1})'''
    digits = '''        mid, borrow, high = n("height_mid"), n("gap_borrow"), n("height_hi")
        floor_nearest(c, "gap_round", "gap_unbias", "gap_correct", {lo: 1}, 256, mid)
        c.step("gap_correct", {lo: -1}, 1, {borrow: 1})
        upper = {hi: 1, borrow: -1}
        c.invariant("gap_split", upper, 0, MAX_GAP >> 16)
        c.step("gap_split", upper | {dflags[1]: 512}, 512 + (MAX_NEAR_GAP >> 16) + 1, {"fault": 1})
        c.step("gap_split", upper, 256, {high: 1})
        height = [n(f"height{i}") for i in range(4)]
        for src, out in (({lo: 1, mid: -256}, height[0]), ({mid: 1, borrow: 256}, height[1]),
                         (upper | {high: -256}, height[2]), ({high: 1}, height[3])):
            c.linear("gap_digits", src, {out: 1})'''
    changes = (
        ('if a == "gap":', 'if a in ("gap", "gap_digits"):'),
        ('{y: 1}, CY - 1, {"fault": 1}', '{y: 1}, CY, {"fault": 1}'),
        ('{y: 1}, CY + 2, {"fault": -1}', '{y: 1}, CY + 1, {"fault": -1}'),
        ("range(2, MAX_ROW_DISTANCE + 1)", "range(1, MAX_ROW_DISTANCE + 1)"),
        (old_gap, gap),
        ('''        c.linear("gap", {signed_gap: 1}, {gap: 1})
        c.linear("gap", {signed_gap: -2}, {gap: 1}, when=below)''',
         '''        negative = n("gap_negative")
        # Saturate the sign witness to one high limb, then inspect the signed low limb.
        c.step("gap_sign", {sign_hi: -65536, slo: -1}, 1, {negative: 1})
        for target, signed in ((lo, slo), (hi, shi)):
            c.linear("gap", {signed: 1}, {target: 1})
            c.linear("gap", {signed: -2}, {target: 1}, when=negative)'''),
        (old_digits, digits),
        ('n("dist"), steps=7, drop=2)', 'n("dist"), steps=8, drop=2)[:4]'),
        ('n(f"numerator_{axis}"), steps=7, drop=4)', 'n(f"numerator_{axis}"), steps=8, drop=4)[:4]'),
    )
    for before, after in changes:
        require(source.count(before) == 1, "The pinned wide north ray formula moved")
        source = source.replace(before, after)
    return split_ratio_source(source, 23)


def south_return_source(source):
    """Admit distance-one rows only where the original single-word divide stays exact."""
    changes = (
        ('if a == "gap":', 'if a in ("gap", "height_products"):'),
        ('{y: 1}, CY - 1, {"fault": 1}', '{y: 1}, CY, {"fault": 1}'),
        ('{y: 1}, CY + 2, {"fault": -1}', '{y: 1}, CY + 1, {"fault": -1}'),
        ("range(2, MAX_ROW_DISTANCE + 1)", "range(1, MAX_ROW_DISTANCE + 1)"),
        ('        dist = multiply(c, "height_products", height, slope, n("dist"), steps=7, drop=2)',
         '''        near_excess = n("near_excess")
        c.step("gap_correct", {gap: 1}, MAX_NEAR_GAP + 1, {near_excess: 1})
        c.step("gap_digits", {dflags[1]: 1, near_excess: 1}, 2, {"fault": 1})
        dist = multiply(c, "height_products", height, slope, n("dist"), steps=7, drop=2)'''),
    )
    for before, after in changes:
        require(source.count(before) == 1, "The pinned south return ray formula moved")
        source = source.replace(before, after)
    return source


def route_builder(rays, domain):
    """Adapt the pinned ray builder's signed formulas without altering its phases or ABI."""
    source = getsource(rays.build)
    require(digest(source.encode("utf-8")) == SOURCE_BUILD_SHA256, "The pinned stock ray builder changed")
    if domain == WEST_DOMAIN:
        return rays.build
    north = domain["YAW_LO"] == domain["YAW_HI"] == NORTH_DOMAIN["YAW_LO"]
    positive_sine = domain == EAST_DOMAIN or north
    positive_cosine = not north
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
    if domain == NORTH_LIFT_DOMAIN:
        source = wide_north_source(source)
        namespace.update(wide_layout(rays))
    elif domain in (SOUTH_RETURN_DOMAIN, SOUTH_PROJECTILE_DOMAIN):
        source = south_return_source(source)
        if domain == SOUTH_PROJECTILE_DOMAIN:
            source = split_ratio_source(source, 24, negative_x=True)
    exec(compile(source, "<route-plane-ray-builder>", "exec"), namespace)
    return namespace["build"]


def compile_planes(study, domain=RAY_DOMAIN):
    require(domain in (*CALIBRATION_DOMAINS.values(), RAY_DOMAIN),
            "Route plane yaw domain is unqualified")
    delivery = interactive_planes.load_delivery(study)
    rays, plane = delivery.rays, delivery.p
    for path, expected in delivery.IMMUTABLE.items():
        require(delivery.w.file_sha(path) == expected, f"Stock plane asset changed at {path.name}")
    angles = plane.opaque.Angles(plane.SOURCE, Counter())
    assets = plane.Assets(plane.SOURCE, plane.WAD, plane.SUPPORT)
    flat_base = assets.lump_ids["F_START"] + 1
    ray_build = route_builder(rays, domain)
    layout = wide_layout(rays) if domain == NORTH_LIFT_DOMAIN else {}
    archived_domain = {key: domain[key] for key in RAY_DOMAIN}
    with patch.multiple(rays, build=ray_build, **archived_domain, **layout):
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
    south = compiled.domain in (SOUTH_RETURN_DOMAIN, SOUTH_PROJECTILE_DOMAIN)
    if south:
        require(abs(scene.z) <= 1 << 24, "The south return camera does not fit a signed FP32 integer")
    for y, _, _, height, _, _ in scene.commands:
        if height is None:
            continue
        if south:
            require(abs(height) <= 1 << 24, "The south return plane height does not fit a signed FP32 integer")
        distance = abs(y - rays.CY)
        cap = compiled.domain.get("MAX_NEAR_GAP", 0) if distance == 1 else compiled.domain["MAX_GAP"]
        require(1 <= distance <= rays.MAX_ROW_DISTANCE and 0 < cap and abs(height - scene.z) <= cap,
                "Live plane span exceeds the south ray program's admitted gap or row")


def source_spans(compiled, state):
    scene = input_scene(compiled, state)
    check_yaw(compiled, scene)
    scene.walk(len(scene.map.nodes) - 1)
    scene.draw_planes()
    check_spans(compiled, scene)
    return scene


def ray_words(entry, yaw, z, pairs):
    zhi, zlo = divmod(z, 1 << 16)
    words = [yaw, zlo, zhi]
    for height, y in pairs:
        hi, lo = divmod(height, 1 << 16)
        words.extend((lo, hi, y))
    return dict(zip(entry, words, strict=True))


def ray_entries(compiled, scene):
    delivery = compiled.delivery
    if compiled.domain != NORTH_LIFT_DOMAIN:
        yield from delivery.ray_input(scene)
        return
    rays = delivery.rays
    entry = compiled.serial["rays"].wire["entry_fields"]
    for group, _ in delivery.ray_input(scene):
        pairs = group + [(scene.z, 0)] * (rays.LANES - len(group))
        yield group, ray_words(entry, scene.angle >> delivery.p.FINE_SHIFT, scene.z, pairs)


def run_linked(compiled, scene, model, output, records):
    delivery = compiled.delivery
    if compiled.domain != NORTH_LIFT_DOMAIN:
        return delivery.combined_stage(compiled.programs, scene, model, output, records)
    batches = tuple(ray_entries(compiled, scene))
    with patch.object(delivery, "ray_input", lambda _: iter(batches)):
        return delivery.combined_stage(compiled.programs, scene, model, output, records)


def check_extended_arithmetic(compiled):
    rays, angles = compiled.delivery.rays, compiled.angles
    program = compiled.serial["rays"]
    entry = program.wire["entry_fields"]
    graph = program.circuit
    wide = compiled.domain == NORTH_LIFT_DOMAIN
    stages = wide_layout(rays)["STAGES"] if wide else rays.STAGES
    yaw, cap = compiled.domain["YAW_LO"], compiled.domain["MAX_GAP"]
    near = compiled.domain["MAX_NEAR_GAP"]
    sine, cosine = angles.sine[yaw], angles.sine[yaw + 2048]
    focal = angles.focal_y // rays.opaque.WIDE_CX
    boundaries = [0, 1, 255, 256, 65535, 65536, 65537, cap - 1, cap]
    if wide:
        cut = ((1 << 55) + sine * focal - 1) // (sine * focal)
        boundaries.extend((cut - 1, cut, cut + 1, (1 << 24) - 1, 1 << 24, (1 << 24) + 1))
    elif compiled.domain == SOUTH_PROJECTILE_DOMAIN:
        coefficient = -sine * focal
        cut = ((1 << 56) + coefficient - 1) // coefficient
        boundaries.extend((cut - 1, cut, cut + 1))
    rows = [y for y in range(len(angles.yslope)) if abs(y - rays.CY) >= 2]
    rng = random.Random(1104)
    cases = 192

    def words(direction, camera, pairs):
        if wide:
            return ray_words(entry, direction, camera, pairs)
        return dict(zip(entry, [direction, camera, *(value for pair in pairs for value in pair)], strict=True))

    for start in range(0, cases, rays.LANES):
        center = 256 if wide else min(32, ((1 << 24) - cap) // rays.F)
        camera = rng.randrange(-center * rays.F, center * rays.F)
        pairs, expected = [], []
        for index in range(start, start + rays.LANES):
            gap = boundaries[index] if index < len(boundaries) else rng.randrange(cap + 1)
            y = rows[index % len(rows)] if index >= len(boundaries) else rays.CY + 2 + index % 4
            if index >= cases - rays.LANES:
                gap = (0, 1, near - 1, near)[index % rays.LANES]
                y = rays.CY + (-1 if index % 2 else 1)
            pairs.append((camera + (-gap if index % 2 else gap), y))
            denominator = (1 << 32) * abs(y - rays.CY)
            distance = rays.opaque.fixed_mul(gap, angles.yslope[y])
            falloff = rays.opaque.fixed_div(160 * rays.F, (min(127, distance >> 20) + 1) << 20) >> 13
            expected.append((rays.opaque.trunc_div(gap * sine * focal, denominator),
                             rays.opaque.trunc_div(gap * cosine * focal, denominator),
                             rays.opaque.fixed_mul(cosine, distance), -rays.opaque.fixed_mul(sine, distance), falloff))
        data = words(yaw, camera, pairs)
        for reverse in (False, True):
            packet = rays.evaluate_packet(graph, stages, rays.OUTPUT, data, reverse=reverse, full=start == 0)
            require(list(rays.decode(packet)) == expected, f"Wide north arithmetic differs at sample {start}")
    controls = ((yaw + 1, 0, 0), (yaw, cap + 1, 0), (yaw, -(cap + 1), 0), (yaw, 0, rays.CY),
                (yaw, near + 1, rays.CY + 1), (yaw, -(near + 1), rays.CY - 1))
    for direction, height, y in controls:
        data = words(direction, 0, [(height, y), *([(0, 0)] * (rays.LANES - 1))])
        phase = "entry"
        for _ in stages:
            phase, data = graph.ffn(phase, data, False, False)
            if phase in ("reject", "terminal"):
                break
        require(phase == "reject", "Wide north ray gate admitted an out-of-domain operand")
    return {"exact_pairs_both_orders": cases, "rejected_input_controls": len(controls),
            "height_ingress_words": 2 if wide else 1}


def prove(compiled, state, expected, output):
    delivery = compiled.delivery
    rays = delivery.rays
    scene = source_spans(compiled, state)
    if "MAX_NEAR_GAP" in compiled.domain:
        arithmetic = check_extended_arithmetic(compiled)
    else:
        with patch.multiple(rays, **compiled.domain):
            arithmetic = rays.check_arithmetic(compiled.serial["rays"].circuit, compiled.angles)
    records = {}
    draws, ray_capture, _, writer_capture, _, _ = run_linked(compiled, scene, None, output, records)
    factors, _ = delivery.ray_results(scene, list(ray_entries(compiled, scene)), ray_capture.values, {})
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
    if domain in (SOUTH_RETURN_DOMAIN, SOUTH_PROJECTILE_DOMAIN):
        catalog, _ = draw.adapter.bind_ingress()
        messages = combat_route_hud.pickup_messages(catalog)
        state, widget = combat_route_hud.bind_state(post, read(route.renderer.WIDGET), messages)
        frontend = import_module(draw.generate.__module__)
        with combat_route_hud.draw_scope(frontend):
            opaque = route.renderer.source_draws(draw, state, widget).runs
    else:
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


def sampler_spans(draws):
    """Rebase a wrapped flat origin into the sampler's signed coordinate window."""
    period = 64 << 16
    adjusted = []
    for row in draws:
        if row["kind"] == "span" and row["asset_kind"] == "F" and row["texheight"] == 64:
            fraction = [value if -32 <= value // period <= 32 else value % period for value in row["fraction"]]
            if list(row["fraction"]) != fraction:
                row = row | {"fraction": fraction}
        adjusted.append(row)
    return adjusted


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
            draws, rays, _, writer, _, seconds = run_linked(prepared, scene, prepared.model, output, records)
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
    ingress = sampler_spans(draws) if "MAX_NEAR_GAP" in prepared.domain else draws
    if ingress != draws:
        raw = encode(ingress)
        save_exact(output / "sampler-spans.json", raw)
        report["sampler_spans_sha256"] = digest(raw)
    save_exact(output / "planes.stock.json", encode(report))
    return ingress, report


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
