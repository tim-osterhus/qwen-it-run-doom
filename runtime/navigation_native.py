"""Compare CPU navigation publications with the pinned PrBoom+ fork."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

from runtime import stock_launcher
from runtime.stock_session import require, save_exact


ARCHIVE_SHA256 = "52ab0566e81cbdbd6cad62344a5a590238afdef351956fdeabf53a0a212f2681"
ANCHOR_SHA256 = stock_launcher.ANCHOR_PINS[stock_launcher.CARRY]
ROUTES = {
    "forward-turn": ("32000000", "00000500"),
    "backward-turn": ("ce000000", "00000500"),
}
TICS = (1021, 1022)


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _oracle(study):
    directory = study.resolve(strict=True) / "oracle"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    check = import_module("compare_candidate")
    require(Path(check.__file__).resolve().parent == directory, "Loaded a different native comparator")
    return check


@dataclass(frozen=True)
class NativeRoute:
    trace_path: Path
    trace_sha256: str
    rows: dict
    receipt: dict


def load_route(study, route):
    """Load a pinned branch while preserving the archive's exact trace rows."""
    require(route in ROUTES, f"Unknown navigation branch {route}")
    archive = study.resolve(strict=True) / "freeplay-cpu/oracle/evidence"
    manifest = archive / "verification.json"
    require(_digest(manifest) == ARCHIVE_SHA256, "The pinned navigation verification changed")
    receipt = json.loads(manifest.read_bytes())["routes"][route]
    require(receipt["stock_cut"]["stock_ingress_sha256"] == ANCHOR_SHA256, "Navigation stock anchor differs")
    trace = archive / route / "trace.native.log.gz"
    control = archive / route / "control.native.log.gz"
    trace_sha = _digest(trace)
    require(trace_sha == receipt["trace_sha256"] and _digest(control) == receipt["control_sha256"],
            f"The pinned native trace or control changed for {route}")
    check = _oracle(study)
    rows, _, demo = check.window.read_log(trace, 1020, 1022)
    require(sha256(demo).hexdigest() == receipt["played_demo_sha256"], f"Native command stream differs for {route}")
    for tic, command in zip(TICS, ROUTES[route], strict=True):
        frame = receipt["frames"][str(tic)]
        require(frame["command"]["raw_hex"] == command, f"Navigation receipt has an unexpected command at {tic}")
        indexed = archive / route / f"frame{tic}.indexed"
        require(_digest(indexed) == frame["render"]["indexed_sha256"], f"Native indexed frame changed at {tic}")
    return NativeRoute(trace, trace_sha, rows, receipt)


def compare_cpu_tic(study, reference, directory, tic, render=None, *, parent_post=None):
    """Verify one candidate prestate, successor, ticker journal, and optional render."""
    require(tic in TICS, f"Unsupported navigation tic {tic}")
    check = _oracle(study)
    native, window = check.native, check.window
    data = [(directory / f"{tic}-{kind}.cpu.json").read_bytes() for kind in ("pre", "post", "ticker")]
    pre, post, ticker = map(json.loads, data)
    pre_sha, post_sha, ticker_sha = (sha256(raw).hexdigest() for raw in data)
    require(pre["epoch"] == post["epoch"] == tic, f"CPU publication has the wrong epoch at {tic}")
    if tic == TICS[0]:
        require(pre_sha == ANCHOR_SHA256, "The initial CPU state differs from the stock anchor")
    else:
        previous = parent_post if parent_post is not None else directory / f"{tic - 1}-post.cpu.json"
        previous_data = previous.read_bytes()
        provenance = pre["provenance"]
        require(provenance["source_sha256"]["cpu_poststate"] == sha256(previous_data).hexdigest(), "Stale CPU ticker carry")
        anchor_data = previous.with_name(f"{TICS[0]}-pre.cpu.json").read_bytes()
        require(sha256(anchor_data).hexdigest() == ANCHOR_SHA256, "The parent did not consume the stock anchor")
        continuation = import_module("step4a.state.continuation")
        expected = continuation.next_ingress(json.loads(anchor_data), json.loads(previous_data), provenance)
        require(pre == expected, f"CPU ingress at tic {tic} differs from the carried parent")
    rows = reference.rows[tic]
    raw_tic, offset, width, effective = window.one(rows, "FS_DEMO")
    command = post["demo"]["command"]
    require((int(raw_tic), int(offset), int(width)) == (tic, pre["demo"]["offset"], 4)
            and command == stock_launcher.command_fields(effective)
            and post["demo"]["offset"] == int(offset) + 4, f"CPU command or cursor differs at {tic}")

    check.validate_links(pre)
    check.validate_links(post)
    tables = native.oracle.TIC["parse_tables"](rows, window.load_rom())
    native.compare_snapshot(pre, rows, "tick-before", tables)
    native.compare_snapshot(post, rows, "tick-after", tables)
    native.compare_demo(pre | {"demo": pre["demo"] | {"bytes": effective, "command": command}},
                        rows, "tick-before", tic)
    native.compare_demo(post, rows, "tick-after", tic)
    native.compare_view(pre, reference.rows[tic - 1])
    native.compare_view(post, rows)
    hidden = check.compare_tail(pre, post, rows, historical=False)
    require(post["scratch"]["line_stamps_sha256_i32le"] == check.stamps_hash(post["line_stamps"]),
            f"CPU line stamp hash differs at {tic}")
    expected_display = post["boundary"] | {k: post["publication"][f"{k}_next"] for k in ("gametic", "maketic")}
    require(expected_display == native.oracle.numeric("BOUNDARY", window.one(rows, "FS_BOUNDARY", "display-after")),
            f"CPU display clocks differ at {tic}")
    native.compare_scratch_and_tail(post | {"validcount": post["validcount"] + 1}, rows, "display-after")

    stop = next(i for i, row in enumerate(rows) if row[:2] == ["FS_RNG", "tick-after"])
    rng = native.compare_rng(pre, post, rows[:stop], tables)
    expected_rng = [list(map(int, (*row[1:4], row[-1]))) for row in rows[:stop] if row[0] == "FS_RAND"]
    require(ticker["trace"]["rng_events"] == expected_rng, f"Ordered CPU RNG events differ at {tic}")
    order = check.compare_order(ticker, rows, check.source_action_names(), tic, ticker["trace"]["psprite_entries"])
    report = {
        "frame": tic, "command_hex": effective, "command_offset": int(offset), "prestate_sha256": pre_sha,
        "poststate_sha256": post_sha, "ticker_sha256": ticker_sha, "rng_draws": rng,
        "ticker_positions": ticker["total_positions"], "ticker_ffn_rows": ticker["ffn_rows"],
        "state": {"typed_world": list(native.WORLD), "clocks": True, "cursor": True, "camera": True,
                  "scratch": True, "tail": True, "line_stamps": True, "rng_carry": True},
        "native_hidden_state": hidden, **order,
    }
    if render is not None:
        rendered = check.read(render / "cpu-render.json")
        require(rendered["frame"] == tic and rendered["poststate_sha256"] == post_sha,
                f"Render does not bind the CPU state at {tic}")
        report["render"] = check.compare_render(render, rows, tic) | {
            "sampler_positions": rendered["sampler_positions"], "sampler_row_orders": rendered["row_orders"],
            "scope": rendered["scope"],
        }
    return report


def compare_cpu_route(study, route, directory, renders=None):
    reference = load_route(study, route)
    frames = [compare_cpu_tic(study, reference, directory, tic,
                              renders / f"render-{tic}-cpu" if renders is not None else None) for tic in TICS]
    return {
        "schema": "doom-navigation-native-comparison-v1", "branch": route,
        "native_trace_sha256": reference.trace_sha256, "native_control_sha256": reference.receipt["control_sha256"],
        "native_verification_sha256": ARCHIVE_SHA256, "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--route", choices=ROUTES, required=True)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--renders", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()
    report = compare_cpu_route(cli.study, cli.route, cli.directory, cli.renders)
    save_exact(cli.output, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
