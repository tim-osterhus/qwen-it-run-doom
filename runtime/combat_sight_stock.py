"""Stock sight decisions and aperture slope for the terminal thinker callbacks."""

from contextlib import contextmanager
from importlib import import_module
import sys
from unittest.mock import patch

from runtime.stock_session import require


UNIT = 1 << 16
APERTURES = 7
GATE_STAGES = ("entry", "terminal")
BOTTOM = tuple(f"bottom_{i}" for i in range(APERTURES))
TOP = tuple(f"top_{i}" for i in range(APERTURES))
GATE_INPUT = ("reject_bit", "two_sided", "gap", *BOTTOM, *TOP)
GATE_OUTPUT = ("reject", "blocked", *BOTTOM, *TOP)

# The whole quotient has four octal digits. The fixed-point fraction has
# five more octal digits followed by one binary digit.
DIGITS = tuple(f"digit_{i}" for i in range(4))
WHOLE_LIMIT = 8 ** len(DIGITS)
DIVISION = tuple((8, "whole", digit) for digit in DIGITS) + ((8, "fraction", None),) * 5 + (
    (2, "fraction", None),
)
SLOPE_STAGES = (*[f"{phase}_{i}" for i in range(len(DIVISION)) for phase in ("test", "subtract")],
                "split", "unbias", "pack", "terminal")
SLOPE_INPUT = ("divisor", "remainder", *DIGITS, "top_high", "top_low")
SLOPE_OUTPUT = ("clipped", "slope0", "slope1", "slope2", "slope3")
PORTS = ("sight_gate", "sight_slope")


@contextmanager
def eight_apertures():
    """Scope the sight layout to an eight-aperture route qualification."""
    require(APERTURES == 7, "Eight-aperture sight scope must start from the default layout")
    bottom, top = (*BOTTOM, "bottom_7"), (*TOP, "top_7")
    with patch.multiple(sys.modules[__name__], APERTURES=8, BOTTOM=bottom, TOP=top,
                        GATE_INPUT=("reject_bit", "two_sided", "gap", *bottom, *top),
                        GATE_OUTPUT=("reject", "blocked", *bottom, *top)):
        yield


def route(stock, stages):
    circuit = stock.Requests()
    for current, following in zip(stages, (*stages[1:], stages[-1]), strict=True):
        circuit.route(current, following)
    return circuit


def gate_kernel(stock):
    circuit = route(stock, GATE_STAGES)
    circuit.step("entry", {"reject_bit": 1}, 1, {"reject": 1})
    circuit.step("entry", {"two_sided": -1}, 0, {"blocked": 1})
    circuit.step("entry", {"gap": 1}, 0, {"blocked": 1})
    for field in (*BOTTOM, *TOP):
        circuit.step("entry", {field: 1}, 0, {field: 1})
    circuit.seal(GATE_STAGES, GATE_INPUT, GATE_OUTPUT)
    return circuit


def slope_kernel(stock):
    plane = import_module("plane_requests")
    circuit = route(stock, SLOPE_STAGES)
    for i, (radix, quotient, digit) in enumerate(DIVISION):
        test, subtract = f"test_{i}", f"subtract_{i}"
        expanded = {"remainder": radix}
        if digit is not None:
            expanded[digit] = 1
        circuit.linear(subtract, expanded, {"remainder": 1})
        previous = {quotient: radix} if i not in (0, len(DIGITS)) else {}
        circuit.linear(subtract, previous, {quotient: 1})
        for multiple in range(1, radix):
            take = f"take_{multiple}"
            circuit.step(test, expanded | {"divisor": -multiple}, 0, {take: 1})
            circuit.linear(subtract, {"divisor": -1}, {"remainder": 1}, when=take)
            circuit.linear(subtract, {take: 1}, {quotient: 1})

    for i, quotient in enumerate(("fraction", "whole")):
        high = quotient + "_high"
        plane.floor_power_two(circuit, "split", {quotient: 1}, 256, high)
        circuit.linear("unbias", {high: 1}, {high: 1}, -plane.BIAS)
        circuit.linear("pack", {quotient: 1, high: -256}, {f"slope{2 * i}": 1})
        circuit.linear("pack", {high: 1}, {f"slope{2 * i + 1}": 1})

    # Compare the integer halves first. This keeps threshold cancellation
    # exact even when the signed difference spans more than 24 bits.
    difference = {"whole": 1, "top_high": -1}
    circuit.step("split", difference, 1, {"above": 1})
    circuit.step("split", difference, 0, {"equal": 1})
    circuit.step("split", difference, 1, {"equal": -1})
    circuit.step("split", {"fraction": 1, "top_low": -1}, 0, {"low_enough": 1})
    circuit.linear("pack", {"above": 1}, {"clipped": 1})
    circuit.step("pack", {"equal": 1, "low_enough": 1}, 2, {"clipped": 1})
    circuit.seal(SLOPE_STAGES, SLOPE_INPUT, SLOPE_OUTPUT)
    return circuit


def slope_words(numerator, denominator, top):
    require(0 < denominator < UNIT and 0 <= numerator < WHOLE_LIMIT * denominator and 0 < top < 1 << 31,
            "Live sight slope left the positive fixed-point division domain")
    return {"divisor": denominator, "remainder": numerator >> 12, "top_high": top >> 16,
            "top_low": top & 65535} | {name: (numerator >> shift) & 7 for name, shift in zip(
                DIGITS, (9, 6, 3, 0), strict=True)}


def slope(invoke, numerator, denominator, top):
    require(0 < denominator < UNIT and abs(numerator) < (1 << 14) * denominator and -(1 << 31) <= top < 1 << 31,
            "Live sight slope needs an unsaturated FixedDiv")
    if numerator < 0:
        _, magnitude = slope(invoke, -numerator, denominator, 1)
        result = -magnitude
        return result >= top, result
    # P_InterceptVector can produce a small denominator. Carry exact whole
    # multiples of the four-octal-digit window outside the stock divider.
    carry, remainder = divmod(numerator, WHOLE_LIMIT * denominator)
    prefix = carry * WHOLE_LIMIT * UNIT
    clipped, *digits = invoke("sight_slope", slope_words(remainder, denominator, max(1, top - prefix)))
    return bool(clipped or prefix >= top), prefix + int.from_bytes(bytes(digits), "little")


def line_candidates(ray, trace, target, side_of):
    """Yield stamp order and crossed line operands from the compatibility-3 BSP walk."""
    x, y, _, _ = trace
    tx, ty = target["x"], target["y"]
    geometry = ray.world
    stamped = set()

    def visit(node_id):
        while not node_id & 0x8000:
            node = geometry.nodes[node_id]
            side = side_of(x, y, node[:4]) & 1
            if side != side_of(tx, ty, node[:4]):
                yield from visit(node[4 + side])
                side ^= 1
            node_id = node[4 + side]
        for line_id in ray.sublines[node_id & 0x7fff]:
            ax, ay, bx, by, flags, _, front, back = geometry.lines[line_id]
            line = (ax, ay, bx - ax, by - ay)
            crosses = (line_id not in stamped
                       and side_of(ax, ay, trace) != side_of(bx, by, trace)
                       and side_of(x, y, line) != side_of(tx, ty, line))
            stamped.add(line_id)
            yield line_id, (line, flags, front, back) if crosses else None

    yield from visit(len(geometry.nodes) - 1)


def bottom_comparison(numerator, fraction, bottom):
    # C division truncates toward zero. Above a negative bound means the
    # unrounded quotient is strictly above it. A nonnegative bound needs a
    # whole additional unit in the quotient.
    product = numerator * UNIT
    return (product - bottom * fraction - 1 if bottom < 0 else product - (bottom + 1) * fraction) >> 25


def top_comparison(numerator, fraction, top):
    # A negative quotient truncates upward. Tightening a nonpositive upper
    # bound requires reaching the next lower integer before truncation.
    threshold = top * fraction - 1 if top > 0 else (top - 1) * fraction
    return (threshold - numerator * UNIT) >> 25


def gate_words(control, openings, bottom, top):
    words = dict.fromkeys((*BOTTOM, *TOP), -1) | control
    for slot, (_, floor, ceiling, fraction) in enumerate(openings):
        if floor is not None:
            words[BOTTOM[slot]] = bottom_comparison(floor, fraction, bottom)
        if ceiling is not None:
            words[TOP[slot]] = top_comparison(ceiling, fraction, top)
    return words


def prepare(actor, target, ray, look, los):
    geometry = ray.world
    s1, s2 = (geometry.leaf_sectors[obj["subsector"]] for obj in (actor, target))
    index = s1 * len(geometry.sectors) + s2
    reject_bit = (ray.reject[index >> 3] >> (index & 7)) & 1
    control = {"reject_bit": reject_bit, "two_sided": 1, "gap": -1}
    stamps, openings = [], []
    if reject_bit:
        return control, stamps, openings

    trace = tuple(los[field] for field in ("from_x", "from_y", "dx", "dy"))
    eye, bottom, top = (los[field] for field in ("eye_z", "bottom_slope", "top_slope"))
    for line_id, candidate in line_candidates(ray, trace, target, look.divline_side):
        stamps.append(line_id)
        if candidate is None:
            continue
        line, flags, front, back = candidate
        if not flags & look.ML_TWOSIDED:
            control["two_sided"] = 0
            break
        require(front is not None and back is not None, "Sight needs a two-sided null-sector branch")
        front_floor, front_ceiling = geometry.sectors[front]
        back_floor, back_ceiling = geometry.sectors[back]
        if (front_floor, front_ceiling) == (back_floor, back_ceiling):
            continue
        floor, ceiling = max(front_floor, back_floor), min(front_ceiling, back_ceiling)
        if floor >= ceiling:
            control["gap"] = (floor - ceiling) >> 16
            break
        fraction = look.intercept(trace, line)
        require(0 < fraction <= UNIT and -(1 << 31) <= bottom < top < 1 << 31,
                "Live sight left the admitted aperture comparison domain")
        openings.append((len(stamps), floor - eye if front_floor != back_floor else None,
                         ceiling - eye if front_ceiling != back_ceiling else None, fraction))
    return control, stamps, openings


def check(world, actor, target, ray, look, invoke):
    los = look.los_projection(actor, target)
    control, stamps, openings = prepare(actor, target, ray, look, los)
    start = 0
    while True:
        batch = openings[start:start + APERTURES]
        words = gate_words(control, batch, los["bottom_slope"], los["top_slope"])
        packet = dict(zip(GATE_OUTPUT, invoke("sight_gate", words), strict=True))
        if packet["reject"]:
            return False
        blocked = bool(packet["blocked"])
        next_start = start + len(batch)
        selected = [i for i in range(len(batch)) if packet[BOTTOM[i]] or packet[TOP[i]]]
        if selected:
            i = selected[0]
            if len(selected) > 1:
                # A bound can only tighten. Recheck at the next aperture
                # flagged under the older, wider interval.
                next_start = start + selected[1]
            end, floor, ceiling, fraction = batch[i]
            clipped = False
            if packet[BOTTOM[i]]:
                clipped, los["bottom_slope"] = slope(invoke, floor, fraction, los["top_slope"])
            if packet[TOP[i]]:
                above, los["top_slope"] = slope(invoke, ceiling, fraction, los["bottom_slope"] + 1)
                clipped = not above
            if clipped:
                stamps = stamps[:end]
                blocked = True
                break
        if next_start >= len(openings):
            break
        start = next_start
    world["validcount"] += 1
    for line_id in stamps:
        world["line_stamps"][line_id] = world["validcount"]
    world["scratch"]["los"] = los
    return not blocked
