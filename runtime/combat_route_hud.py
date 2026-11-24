"""Carry and render the E1M4 route's single-line HUD messages."""

import re
from unittest.mock import patch

from runtime.stock_session import require


ANCHOR_DISPLAY = 1020
MESSAGE_TIMEOUT = 140  # PrBoom+ HU_MSGTIMEOUT, four seconds at 35 tics per second.
PICKUP_MESSAGES = {60: "GOTHTHBONUS", 61: "GOTARMBONUS"}


def pickup_messages(catalog):
    """Load the mounted Freedoom WAD's text for the admitted pickup events."""
    content = catalog.lump("DEHACKED").decode("ascii")
    overrides = re.findall(r"^(GOTHTHBONUS|GOTARMBONUS)[ \t]*=[ \t]*([^\r\n]+)", content, re.M)
    require(len(overrides) == len(PICKUP_MESSAGES) and {key for key, _ in overrides} == set(PICKUP_MESSAGES.values()),
            "The mounted IWAD must supply both route pickup messages")
    return {key: value.encode("ascii").hex() for key, value in overrides}


def hud_row(tail):
    row = tail["hud"]
    require(len(row) >= 3 and type(row[0]) is int and 0 <= row[0] <= MESSAGE_TIMEOUT
            and row[1] == int(row[0] > 0) and not any(row[2:]), "Unsupported E1M4 HUD message mode")
    return row


def advance(tail, *, pickup_sprite=None):
    """Advance HU_Ticker using the last successful pickup sprite, when present."""
    row = hud_row(tail)
    if pickup_sprite is None:
        counter = max(0, row[0] - 1)
        return tail | {"hud": [counter, int(counter > 0), *row[2:]]}
    require(pickup_sprite in PICKUP_MESSAGES, f"Unadmitted route pickup sprite {pickup_sprite}")
    return tail | {"hud": [MESSAGE_TIMEOUT, 1, *row[2:]], "hud_message": PICKUP_MESSAGES[pickup_sprite]}


def clock_ingress(words, *, pickup_sprite=None):
    """Select pickup operands after thinker dispatch, leaving the stock clock ABI intact."""
    if pickup_sprite is None:
        return words
    require(pickup_sprite in PICKUP_MESSAGES, f"Unadmitted route pickup sprite {pickup_sprite}")
    # The stock circuit decrements a visible timer. Feed one extra tic for the reset that HU_Ticker applies last.
    return words | {"hud_counter": MESSAGE_TIMEOUT + 1, "hud_message_on": 1, "hud_protected": 0}


def commit_clock(before, after, *, pickup_sprite=None):
    """Check the committed stock HUD words and attach the successful pickup's message key."""
    expected = advance(before, pickup_sprite=pickup_sprite)
    require(after["hud"] == expected["hud"], "Stock route HUD clock differs from its carried transition")
    if pickup_sprite is not None:
        after["hud_message"] = expected["hud_message"]
    require(after.get("hud_message") == expected.get("hud_message"), "Stock route HUD lost its carried message")


def verify_ticker(verify, pre, post, *, pickup_sprite=None, **kwargs):
    """Verify the route HUD separately and delegate the rest to the pinned ticker validator."""
    old, new = pre["tail_entry"], post["tail_entry"]
    expected = advance(old, pickup_sprite=pickup_sprite)
    require(new["hud"] == expected["hud"] and new.get("hud_message") == expected.get("hud_message")
            and ("hud_message" in new) == ("hud_message" in expected), "Typed route HUD changed")
    if old["hud"][0] > 1 and "hud_message" not in old and pickup_sprite is None:
        return verify(pre, post, **kwargs)

    def legacy_hud(state, counter):
        tail = state["tail_entry"] | {"hud": [counter, 1, *state["tail_entry"]["hud"][2:]]}
        tail.pop("hud_message", None)
        return state | {"tail_entry": tail}

    # Only the already checked HUD fields are adapted to the legacy verifier's positive countdown domain.
    verify(legacy_hud(pre, 2), legacy_hud(post, 1), **kwargs)
    return post


def bind_state(post, anchor, messages):
    """Project the carried ticker HUD into the existing source renderer's inputs."""
    tail = post["tail_entry"]
    counter, visible, *_ = hud_row(tail)
    frame, gametic = post["frame"], post["boundary"]["gametic"]
    elapsed = gametic - anchor["gametic"]
    require(frame == post["epoch"] and 0 <= elapsed == frame - ANCHOR_DISPLAY,
            "The route HUD clock does not descend from the display 1020 widget")
    key = tail.get("hud_message")
    if key is None:
        require(counter == max(0, anchor["message_counter"] - elapsed), "Active route HUD lost its message identity")
    else:
        require(key in messages, f"Unrecognized carried HUD message {key}")
    widget = anchor | {"message_counter": counter + 1, "visible": bool(visible), "gametic": gametic}
    if key is not None:
        widget["text_hex"] = messages[key]
    state = post | {"tail": {"hud_counter": counter, "status": tail["status"],
                             "animations": [(kind, index, value) for kind, _, _, _, index, value in tail["animations"]]}}
    return state, widget


def font_column(patch, column):
    """Read the PrBoom+ patch column, wrapping only tileable fonts at the edge."""
    if 0 <= column < patch.width:
        return column
    first_top = patch.columns[0][0][0] if patch.columns[0] else 255
    holes = any(len(posts) > 1 or (posts[0][0] if posts else 255) != first_top for posts in patch.columns)
    corners = sum((x == 0 or x == patch.width - 1) and (top == 0 or top + length >= patch.height)
                  for x, posts in enumerate(patch.columns) for top, length in posts)
    return max(0, min(patch.width - 1, column)) if holes and corners != 4 else column % patch.width


def draw_hud(render, widget, frontend):
    """Emit the source HUD columns with PrBoom+'s tileable-font rule."""
    if not render.state["tail"]["hud_counter"] or not widget["visible"]:
        return
    width, height = frontend.WIDTH, frontend.HEIGHT
    xstep, left, right = frontend.stretch_bounds(width, 320)
    ystep, top, bottom = frontend.stretch_bounds(height, 200)
    x, y, color = widget["x"], widget["y"], widget["color"]
    chars = iter(bytes.fromhex(widget["text_hex"]).decode("ascii").upper())
    for char in chars:
        if char == "\n":
            x, y = 0, y + 8
        elif char == "\t":
            x = x - x % 80 + 80
        elif char == "\x1b":
            code = next(chars, "")
            if code and code.isdigit():
                color = int(code)
        elif "!" <= char <= "\x7f":
            key = f"STCFN{ord(char):03d}" if ord(char) <= 95 else f"STBR{ord(char):03d}"
            patch_id = render.assets.lump_ids[key]
            patch = render.assets.get("P", patch_id)
            if x + patch.width - patch.left > 320:
                break
            render.layer_work["hud_glyphs"] += 1
            px, py = x - patch.left, y - patch.top
            first = left[px] if 0 <= px <= 320 else frontend.trunc_div(px * width, 320)
            edge = px + patch.width
            last = right[edge - 1] if 0 <= edge <= 320 else frontend.trunc_div(edge * width - 1, 320)
            upper = top[py] if 0 <= py <= 200 else frontend.trunc_div(py * height, 200)
            edge = py + patch.height
            lower = bottom[edge - 1] if 0 <= edge <= 200 else frontend.trunc_div(edge * height, 200)
            for xx in range(max(0, first), min(width, last + 1)):
                col = font_column(patch, ((xx - first) * xstep) >> 16)
                render.layer_work["hud_columns"] += 1
                for post_y, count in patch.columns[col]:
                    render.layer_work["hud_posts"] += 1
                    y0, y1 = py + post_y, py + post_y + count - 1
                    lo = top[y0] if 0 <= y0 <= 200 else frontend.trunc_div(y0 * height, 200)
                    hi = bottom[y1] if 0 <= y1 <= 200 else frontend.trunc_div(y1 * height, 200)
                    if hi < 0 or hi < upper or lo >= height or lo >= lower:
                        continue
                    offset = max(0, upper, lo) - lo
                    lo, hi = lo + offset, min(height - 1, hi)
                    if lo <= hi:
                        base = col * patch.height + post_y + offset
                        render.emit("hud", "P", patch_id, patch, xx, lo, hi, ystep, base, (lo * ystep) & 65535, -1, color)
            render.flush_after.add(len(render.runs))
            x += patch.width
        else:
            x += 4
            if x >= 320:
                break


def draw_scope(frontend):
    """Install the same HUD draw policy in the source and terminal geometry paths."""
    return patch.object(frontend.LayerRenderer, "draw_hud", lambda layer, widget: draw_hud(layer, widget, frontend))
