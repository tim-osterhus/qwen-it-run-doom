"""Bind stock draw geometry to the opening E1M4 south-route camera tiles."""

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from runtime import combat_bsp_branch as bsp, combat_live_draw_stock as live
from runtime.combat_discharge_render import MF_TRANSLUCENT
from runtime import combat_projection_probe as projection, interactive_projection
from runtime import stock_launcher
from runtime.build_projection import require_slope_domain
from runtime.combat_discharge_stock import pinned_model
from runtime.combat_weapon_stock import SHARED_SHA
from runtime.stock_session import digest, encode, read, require, save_exact
from stock_draw.bsp import bind_inputs, ordered_events
from verify_evidence import one


def bind_light(state):
    player = state["player"]
    if "extralight" in player:
        return state
    require(player["flash_state"] == -1, "A route weapon flash needs an emitted extra light value")
    return state | {"player": player | {"extralight": 0}}


def admitted_cases(study, states):
    """Compile separate WAD programs for whole-map-unit camera rectangles."""
    cases = {}
    for entry in states:
        state = bind_light(entry)
        frame = state["frame"]
        require(frame == state["epoch"] and frame not in cases, "Invalid south-route geometry epoch")
        admit, frontend, angles, domain, root, code, image, points, options, graph = bsp.setup(
            study, [(str(frame), state, None)])
        camera = bsp.camera_from(state)
        require(camera["pitch"] == 0 and camera["angle"] >> 29 == 6, "Geometry needs the opening south-facing camera")
        require_slope_domain(domain, points)
        tile = {axis: [camera[axis] & ~1, (camera[axis] + 1) & ~1] for axis in "xy"}
        yaw = camera["angle"] // admit.FINE * admit.FINE
        tile["angle"] = [yaw, yaw + 64 * admit.FINE]
        require(not any(all(max(case.domain[key][0], domain[key][0]) <= min(case.domain[key][1], domain[key][1])
                            for key in domain) for case in cases.values()), "South-route camera domains overlap")
        cases[frame] = SimpleNamespace(admit=admit, frontend=frontend, angles=angles, domain=domain, tile=tile,
                                       root=root, code=code, image=image, points=points, options=options, graph=graph)
    require(cases, "Expected a south-route camera domain")
    return cases


def export_projection(study, work, cases, binding):
    """Export the signed slope/atan circuit and reuse the pinned screen circuit."""
    domains = interactive_projection.normalize_domains([case.domain for case in cases.values()])
    baseline = work / "projection" / interactive_projection.MANIFEST
    # The two-load path only needs the domain metadata of the serial manifest.
    baseline.parent.mkdir(parents=True, exist_ok=True)
    save_exact(baseline, encode({"schema": interactive_projection.SCHEMA, "runtime": "stock Prism b12128",
                                 "domains": domains}))
    variant = work / "projection-two-load" / interactive_projection.MANIFEST
    if not variant.is_file():
        interactive_projection.export_two_load(variant.parent, study, binding, baseline)
    return baseline, variant


@contextmanager
def prepare(study, states, work, *, shared=None, defer_language=True):
    """Prepare geometry models and bindings before accepting the live ticker state."""
    study = Path(study).resolve(strict=True)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cases = admitted_cases(study, states)
    api, models = (import_module(name) for name in ("stock_dispatch", "stock_models"))
    api.range_run.library_pins()
    base, stock_language = pinned_model(api)
    shared = Path(shared).resolve(strict=True) if shared is not None else stock_language
    require(work.drive.lower() == shared.drive.lower(), "Use the south-route language shard volume")
    binding = {"original": str(base), "original_sha256": stock_launcher.BASE_CHECKPOINT_SHA256,
               "language": str(shared), "language_sha256": SHARED_SHA}
    manifest, variant = export_projection(study, work, cases, binding)
    extension, requests = (import_module(name) for name in ("extended_tile", "plane_requests"))
    clip = study.parent / "models/resume-3a-staging/clip-step.temporary.gguf"
    models.resolve(clip, read(clip.with_suffix(".manifest.json"))["sha256"])
    mounted = {}

    def checkpoint(name, wire, weights):
        row_pin = wire["row_sha256"]
        key = name, row_pin
        if key not in mounted:
            path = work / f"{name}-{row_pin[:16]}.gguf"
            mounted[key] = live.checkpoint(models, path, wire, weights(), base, shared)
        return mounted[key]

    for frame, case in cases.items():
        admit, graph, angles = case.admit, case.graph, case.angles
        case_dir = work / str(frame)
        case_dir.mkdir(exist_ok=True)
        save_exact(case_dir / "wad-program.bin", case.image)
        circuit = admit.live_dispatch.build(case.code, model_facts=True)
        fields = (*admit.live_dispatch.IDENTITY, "selected_first", "selected_end")
        score = admit.live_dispatch.stock.SCORE
        wire = {"draft_count": len(circuit.actions), "row_sha256": requests.row_fingerprint(circuit),
                "score_lanes": list(range(score, score + 7)), "terminal_action": circuit.actions["wall_reply"],
                "request": {"group": 3, "gain": 256, "tag_channel": len(fields)}}
        case.pc_model = checkpoint("pc", wire, lambda: requests.packet_weights(circuit, wire, fields))
        case.control_model = checkpoint("selector", graph.abi(), graph.weights)
        with admit.work_domain(case.tile):
            distance = admit.distance.build(True, combined=True, along=True)
            joined = extension.join(angles)
            distance_wire = admit.distance.abi(distance, True, True, True)
            joined_wire = extension.abi(joined)
            distance_model = checkpoint("distance", distance_wire,
                                        lambda: admit.distance.weights(distance, True, True, True))
            joined_model = checkpoint("scale", joined_wire, lambda: extension.weights(joined))
        case.scale_models = {frame: SimpleNamespace(
            domain=case.tile, distance=(distance_model, distance_wire, distance), joined=(joined_model, joined_wire, joined),
            seeds=extension.cells.seed_rows(joined, angles, compact_key=True))}
        case.api, case.models, case.clip = api, models, clip
        case.base, case.shared, case.circuit, case.extension = base, shared, circuit, extension
        case.manifest = manifest

    from projection_transport import CAP, checked_bus

    first = next(iter(cases.values()))
    feedback = checked_bus(study / "renderer/projection-ctx2048/projection_feedback_ctx2048.exe")
    environment = api.environment()
    environment.pop("QWENPU_RENDER_DEFER_LANGUAGE", None)
    with projection.stock_windows(study, manifest, first.angles, two_load=variant) as project:
        yield SimpleNamespace(study=study, work=work, cases=cases, geometry=first, physical=True, control=None,
                              environment=environment, feedback=feedback, capacity=CAP,
                              defer_language=defer_language, project=project)


def produce(prepared, state, output, positions, reports):
    """Return the downstream draw operands from fresh stock geometry terminals."""
    state = bind_light(state)
    frame = state["frame"]
    require(frame == state["epoch"] and frame in prepared.cases and prepared.control is not None,
            "The south-route geometry was not armed for this ticker epoch")
    geometry = prepared.cases[frame]
    producer = SimpleNamespace(**(vars(prepared) | {"geometry": geometry}))
    reports["wad_program_sha256"] = geometry.graph.program_pin
    reports["stock_control_sha256"] = prepared.control_sha256
    with live.activate(producer):
        return live.draw_geometry(producer, state, frame, output, positions, reports)


def geometry_effects(scene, core, scales):
    camera = core["camera"]
    endpoints = [(seg, (camera["angle"] + scene.angles.rays[col]) & 0xffffffff, scales[seg, col])
                 for seg, first, end, _ in core["fragments"]
                 for col in ((first, end - 1) if first + 1 < end else (first,))]
    return {"frame": core["frame"], "camera": [*(camera[key] for key in ("x", "y", "viewz", "angle")), 80, 50],
            "wall_ranges": scene.wall_ranges, "clip_columns": scene.clip_columns, "scale_endpoints": endpoints}


def compare_effects(rows, effects):
    frame = effects["frame"]
    require(list(map(int, one(rows, "OR_CAMERA")))[:6] == effects["camera"], f"Native camera differs at {frame}")
    observed = {"wall_ranges": [tuple(map(int, row[1:6])) for row in rows if row[0] == "OR_RANGE"],
                "clip_columns": [tuple(map(int, row[3:7] + row[-2:])) for row in rows if row[0] == "OR_CLIP"],
                "scale_endpoints": [tuple(map(int, (row[1], row[2], row[-1]))) for row in rows if row[0] == "OR_SCALE"]}
    result = {}
    for name, sequence in observed.items():
        raw = encode(sequence)
        require(raw == encode(effects[name]), f"Ordered native geometry differs for {name} at {frame}")
        result[name] = {"count": len(sequence), "sha256": digest(raw)}
    return result


def compare_native(rows, scene, core, scales):
    """Compare ordered native geometry after producing the live terminals."""
    return compare_effects(rows, geometry_effects(scene, core, scales))


def compare_published(rows, report):
    path = Path(report["effects_path"])
    require(digest(path.read_bytes()) == report["effects_sha256"], "Published stock geometry effects changed")
    return compare_effects(rows, read(path))


def bus_evidence(output, reports):
    buses = {f"projection-{role}": receipt for role, receipt in reports["projection"]["buses"].items()}
    buses.update(selector=reports["bsp_selector"], distance=reports["wall_distance"], scale=reports["endpoint_scale"],
                 dispatch=reports["dispatch_and_clip"]["dispatch"], core=reports["dispatch_and_clip"]["clip"])
    return {role: {"path": str(output / f"{role}.bus.json"), "sha256": entry["bus_sha256"],
                   "positions": entry["positions"]} for role, entry in buses.items()}


def texture_column(render, wall, x, frontend):
    distance, offset = wall["basis"]
    angle = render.map.seg_basis[wall["seg"]][5]
    ray = (render.angle - angle + render.angles.rays[x]) & frontend.U32
    return (offset - frontend.fixed_mul(render.angles.tangent[ray >> frontend.FINE_SHIFT], distance)) >> 16


def wall_light(render, wall):
    (x0, y0), (x1, y1) = wall["vertices"]
    contrast = -2 if y0 == y1 else 2 if x0 == x1 else 0
    return (wall["front_back"][0]["light"] >> 3) + 2 * render.extralight + contrast


def emit_walls(render, walls, tiles, frontend, physical):
    for tile in tiles:
        wall = walls[tile.fragment - 1]
        _, side, front, back = physical.source_fields(render, wall["seg"])
        dims, flags, z = render.map.texture_dims, wall["line_flags"], render.z
        height = front.ceiling - front.floor
        peg_bottom, peg_top = flags & 16, flags & 8
        tiers = {}
        for tier in {span[1] for span in tile.spans}:
            if tier == "mid":
                tex = side["midtexture"]
                anchor = front.floor + dims[tex][1] * frontend.F if peg_bottom else front.ceiling
                gap = height
            elif tier == "upper":
                tex = side["toptexture"]
                anchor = front.ceiling if peg_top else back.ceiling + dims[tex][1] * frontend.F
                gap = front.ceiling - back.ceiling
            else:
                tex = side["bottomtexture"]
                sky_join = front.ceilingpic == back.ceilingpic == render.map.skyflat
                ceiling = back.ceiling if sky_join else front.ceiling
                anchor = ceiling if peg_bottom else back.floor
                gap = front.floor - back.floor
            tex = render.translation.get((1, tex), tex)
            texheight = dims[tex][1]
            tiled = wall["flags"][-1] and not side["rowoffset"] and 0 < gap < texheight * frontend.F
            tiers[tier] = tex, 0 if tiled else texheight, anchor - z + side["rowoffset"] % (texheight * frontend.F)
        light = wall_light(render, wall)
        for lane, tier, lo, hi in tile.spans:
            x = tile.x + lane
            scale = wall["scale1"] + (x - wall["first"]) * wall["scale_step"]
            tex, texheight, anchor = tiers[tier]
            colormap = render.colormap(light, min(47, (scale * 160 // frontend.WIDE_CX) >> 12), wall=True)
            render.add_column("wall", x, lo, hi, frontend.U32 // scale, texheight, tex,
                              texture_column(render, wall, x, frontend), anchor, colormap)


def world_ranges(render, walls, frontend):
    for wall in walls:
        seg, first, end = (wall[key] for key in ("seg", "first", "end"))
        front, back = wall["front_back"]
        top_height = bottom_height = None
        if wall["flags"][-1]:
            top_height, bottom_height = -frontend.A180, frontend.A180 - 1
            top_clip = (frontend.HEIGHT,) * (end - first)
            bottom_clip = (-1,) * (end - first)
        else:
            if front["floor"] > back["floor"]:
                bottom_height = front["floor"]
            elif back["floor"] > render.z:
                bottom_height = frontend.A180 - 1
            if front["ceiling"] < back["ceiling"]:
                top_height = front["ceiling"]
            elif back["ceiling"] < render.z:
                top_height = -frontend.A180
            if any(before != after for _, _, _, before, after in wall["columns"]):
                if bottom_height is None:
                    bottom_height = back["floor"]
                if top_height is None:
                    top_height = back["ceiling"]
            top_clip, bottom_clip = (tuple(column[i] for column in wall["columns"]) for i in (1, 2))
        texture = wall["side"]["midtexture"] if back else 0
        if not texture and top_height is None and bottom_height is None:
            continue
        masked, texturemid = {}, 0
        light = (front["light"] >> 3) + 2 * render.extralight
        if texture:
            top_height = -frontend.A180 if top_height is None else top_height
            bottom_height = frontend.A180 - 1 if bottom_height is None else bottom_height
            texture = render.translation.get((1, texture), texture)
            width, height = render.map.texture_dims[texture]
            masked = {x: texture_column(render, wall, x, frontend) % width for x in range(first, end)}
            anchor = (max(front["floor"], back["floor"]) + height * frontend.F if wall["line_flags"] & 16
                      else min(front["ceiling"], back["ceiling"]))
            texturemid = anchor - render.z + wall["side"]["rowoffset"]
            light = wall_light(render, wall)
        render.drawsegs.append(frontend.DrawSeg(seg, first, end, wall["scale1"], wall["scale2"], wall["scale_step"],
                                                top_height, bottom_height, top_clip, bottom_clip, masked,
                                                texture, texturemid, light))


def close_planes(render, core, prefix, journal):
    fragments = iter(journal.fragments(core, prefix.with_suffix(".clips.bin"), production=True))
    members = range(0)
    for event in ordered_events(core["leaf_events"], core["fragments"]):
        if event["type"] == "leaf":
            keys, members = journal.leaf_keys(render, event, production=True)
            for side, key in keys.items():
                setattr(render, side, render.find_plane(*key) if key else None)
            continue
        fragment = next(fragments)
        require(fragment.segment in members and fragment.ordinal == event["fragment"],
                "Stock plane bounds do not match their ordered wall and leaf")
        paired = fragment.checks["ceiling"] and render.ceiling is render.floor
        for side in ("ceiling", "floor"):
            if fragment.checks[side]:
                plane = render.check_plane(getattr(render, side), fragment.first, fragment.end,
                                           force=side == "floor" and paired)
                require(plane is not None, "Stock bounds reference an inactive plane")
                setattr(render, side, plane)
                for x, coverage in fragment.patches[side].items():
                    plane.bounds[x] = coverage
    require(next(fragments, None) is None, "Unused stock plane bounds")
    render.draw_planes()


def terminal_draws(draw, state, widget, geometry, *, plane_scene=None):
    """Schedule source materials, spans and sprites from the stock geometry terminals."""
    from world_ingress import actor_inputs, journal, physical

    frontend = import_module(draw.generate.__module__)
    view, core, prefix, _, _, _, scales, basis, lanes = geometry
    inputs = bind_inputs(view, state, (scales, basis), core["fragments"], core["leaf_events"], core["tiles"], lanes)
    assets = frontend.Assets(draw.adapter.SOURCE, draw.adapter.WAD, draw.adapter.SUPPORT)
    render = frontend.LayerRenderer(view.map, view.angles, state, assets, core["camera"])
    _, tiles, _, _ = physical.read_clips(prefix, core["profile"])
    emit_walls(render, inputs["walls"], tiles, frontend, physical)
    close_planes(render if plane_scene is None else plane_scene, core, prefix, journal)
    for row in render.runs:
        if row["kind"] == "span":
            row.update(asset_kind="F", asset_id=assets.lump_ids[row["asset"]], source_base=0)
        else:
            texture = row["texture_id"]
            row.update(asset_kind="T", asset_id=texture,
                       source_base=row["source_column"] * render.map.texture_dims[texture][1])
        row["translation"] = -1
    opaque = render.runs
    render.runs = []
    seen = set()
    visits = []
    for leaf in inputs["leaves"]:
        visits.append(leaf["sector"] not in seen)
        seen.add(leaf["sector"])
    for actor in actor_inputs(inputs["leaves"], inputs["linked_members"], visits):
        render.project_sprite(actor, actor["light"])
    world_ranges(render, inputs["walls"], frontend)
    render.draw_world()
    require(not any(state["thinkers"][str(actor)]["state"]["flags"] & MF_TRANSLUCENT
                    for actor in render.source_actor_requests), "South-route renderer needs an opaque world overlay")
    render.draw_weapon()
    render.draw_hud(widget)
    render.runs.extend(frontend.progress_requests(state))
    return opaque, render.runs
