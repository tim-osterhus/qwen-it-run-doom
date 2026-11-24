"""Carry the route's rising puffs through source-state and delayed removal callbacks."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

from runtime import combat_route_carry as carry
from runtime.stock_session import require


PUFF_TYPE = 37
LAST_STATE = 96  # S_PUFF4, whose nextstate is S_NULL.
UNLINK_ACTION = "P_RemoveMobj"
REMOVE_ACTION = "P_RemoveThinkerDelayed"


def is_puff(record):
    return record["kind"] in ("mobj", "pending_remove") and record["state"].get("type") == PUFF_TYPE


def mark_pending(world, request):
    from runtime.combat_discharge_world import PUFF_FLAGS

    record = world["thinkers"][str(request.actor)]
    actor = record["state"]
    require(request.action == UNLINK_ACTION and request.source_state == 0 and request.epoch == world["epoch"]
            and record["kind"] == "mobj" and is_puff(record) and actor["state"] == LAST_STATE and actor["tics"] == 0
            and actor["flags"] == PUFF_FLAGS and actor["bnext"] == 0 and actor["touching_sectors"] == [actor["sector"]]
            and not any(actor[key] for key in ("target", "tracer", "lastenemy")), "Puff left its ordinary null-state removal branch")
    actors = {row["id"]: row["state"] for row in world["thinkers"].values() if row["kind"] == "mobj"}
    chain = carry.sector_chains(actors)[actor["sector"]]
    index = next(index for index, item in enumerate(chain) if item is actor)
    predecessor = chain[index - 1] if index else None
    successor = actor["snext"]
    if predecessor is not None:
        predecessor["snext"] = successor
    actor.update(state=0, touching_sectors=[])
    record.update(kind="pending_remove", removed_at=world["epoch"])
    return {"id": request.actor, "action": request.action, "display": request.epoch, "z": actor["z"],
            "sector": actor["sector"], "sector_prev": predecessor["id"] if predecessor else 0, "sector_next": successor}


@contextmanager
def scheduler(thinker, events):
    """Select the generic special operation for a pending puff at its next slot."""
    from runtime.combat_route_lift_live import retire_pending

    actor_words, run_thinkers = thinker.actor_words, thinker.run_thinkers

    def encode_record(record, config, states, phase, target):
        if is_puff(record) and record["kind"] == "pending_remove":
            require(phase == "start" and target is None and record["id"] == record["state"]["id"],
                    "Pending puff needs the generic special dispatch")
            return {"id": record["id"], "strobe": 1}
        return actor_words(record, config, states, phase, target)

    def run(world, callback, **kwargs):
        pending = {}

        def dispatch(request, live):
            record = live["thinkers"][str(request.actor)]
            if not is_puff(record):
                return callback(request, live)
            if record["kind"] == "pending_remove":
                require(request.action == "T_StrobeFlash" and request.source_state is None and request.prior_state is None
                        and record["removed_at"] < request.epoch and record["references"] == 0
                        and record["next"] == 0 and live["sentinel"]["prev"] == request.actor,
                        "Pending puff needs a zero-reference tail slot after its removal tic")
                pending[request] = replace(request, action=REMOVE_ACTION)
                return thinker.CallbackResult()
            if request.action == UNLINK_ACTION:
                events.append(mark_pending(live, request))
                return thinker.CallbackResult(active=False)
            return callback(request, live)

        trace = run_thinkers(world, dispatch, **kwargs)
        trace.callbacks[:] = [pending.get(request, request) for request in trace.callbacks]
        # The stock iterator still owns the visited tail slot. Reclaim it as
        # soon as that walk finishes, before the enclosing ticker tail runs.
        for request in pending.values():
            result = retire_pending(world, request)
            require(result["retired"], "The admitted puff did not retire at its delayed slot")
            events.append(result | {"action": request.action, "display": request.epoch})
        return trace

    with patch.multiple(thinker, actor_words=encode_record, run_thinkers=run):
        yield


def ticker_shape(pre, post, events):
    """Allow exactly the typed pending and retired records in the fixed-shape verifier."""
    rows = pre["thinkers"].copy()
    expected = post["thinkers"]
    require(pre["next_thinker_id"] == post["next_thinker_id"] > max(map(int, expected)), "Puff lifecycle changed the allocation cursor")
    for event in events:
        key = str(event["id"])
        before = rows[key]
        require(is_puff(before) and event["display"] == pre["epoch"], "Puff lifecycle receipt names another object or tic")
        if event["action"] == UNLINK_ACTION:
            after = expected[key]
            require(before["kind"] == "mobj" and after["kind"] == "pending_remove"
                    and after["removed_at"] == pre["epoch"] and after["state"]["state"] == 0
                    and not after["state"]["touching_sectors"], "Puff removal must retain its pending thinker record")
            rows[key] = before | {"kind": "pending_remove", "removed_at": pre["epoch"]}
        else:
            require(event["action"] == REMOVE_ACTION and before["kind"] == "pending_remove"
                    and before["removed_at"] < pre["epoch"] and event["retired"] and key not in expected,
                    "Puff retired outside its delayed thinker slot")
            del rows[key]
    require(rows.keys() == expected.keys(), "Unreceipted thinker change during puff lifecycle")
    return pre | {"thinkers": rows}


def native_snapshot(state, rows, point):
    pending = {key: row for key, row in state["thinkers"].items() if is_puff(row) and row["kind"] == "pending_remove"}
    observed = {row[2] for row in rows if row[:2] == ["FS_OTHER", point] and row[3] == "1"}
    require(pending.keys() <= observed, f"Native {point} pending puff record differs")
    links = carry.thinker_links(rows, point)
    require(all(links[int(key)] == tuple(row[field] for field in ("prev", "next", "references"))
                for key, row in pending.items()), f"Native {point} pending puff links differ")
    projected = state | {"thinkers": {key: row for key, row in state["thinkers"].items() if key not in pending}}
    return projected, [row for row in rows if not (row[:2] == ["TT_LINK", point] and row[2] in pending)]


def native_dispatch(status, rows, events):
    """Verify removal callbacks recorded as pending/free rows by the native observer."""
    expired = [event["id"] for event in events if event["action"] == UNLINK_ACTION]
    retired = [event["id"] for event in events if event["action"] == REMOVE_ACTION]
    selected = {event["id"] for event in events}
    require(expired == [int(row[2]) for row in rows if row[:2] == ["FS_CALL", "after"] and row[3] == "remove"
                        and int(row[2]) in selected], "Native puff pending transitions differ")
    for tag in ("B4_THINKER_FREE", "B4_DISPATCH_RETIRED"):
        require(retired == [int(row[1]) for row in rows if row[0] == tag and int(row[1]) in selected], "Native puff free order differs")
    callbacks = [call for call in status["callbacks"] if call["actor"] in selected
                 and call["action"] in (UNLINK_ACTION, REMOVE_ACTION)]
    require([(call["actor"], call["action"], call["epoch"]) for call in callbacks] ==
            [(event["id"], event["action"], event["display"]) for event in events], "Typed puff lifecycle order differs")
    trace = status["trace"]
    return status | {"trace": trace | {"dispatch_order": [[who, "remove" if who in retired else kind]
                                                            for who, kind in trace["dispatch_order"]]},
                     "callbacks": [call for call in status["callbacks"] if call not in callbacks]}
