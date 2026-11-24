"""Retire E1M4 blood, puffs and exploded fireballs at their own thinker slots."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

from runtime import combat_route_carry as carry, combat_route_puffs as puffs
from runtime.stock_session import require


LAST_STATES = {31: 101, 37: puffs.LAST_STATE, 38: 92}


def is_effect(record):
    return record["kind"] in ("mobj", "pending_remove") and record["state"].get("type") in LAST_STATES


def mark_pending(live, request):
    record = live["thinkers"][str(request.actor)]
    actor = record["state"]
    require(live["boundary"]["compatibility_level"] == 3 and live["demo"]["lump"] == "DEMO1"
            and request.action == puffs.UNLINK_ACTION and request.source_state == 0 and request.epoch == live["epoch"]
            and record["kind"] == "mobj" and is_effect(record) and actor["state"] == LAST_STATES[actor["type"]]
            and actor["tics"] == 0 and actor["flags"] & (1 << 4) and not actor["flags"] & (1 | (1 << 3))
            and actor["bnext"] == 0 and actor["touching_sectors"], "Late effect left the Doom demo removal branch")
    actors = {row["id"]: row["state"] for row in live["thinkers"].values() if row["kind"] == "mobj"}
    chain = carry.sector_chains(actors)[actor["sector"]]
    index = next(index for index, item in enumerate(chain) if item is actor)
    previous, following = chain[index - 1] if index else None, actor["snext"]
    if previous is not None:
        previous["snext"] = following
    # Compatibility 3 playback keeps outgoing references through removal.
    actor.update(state=0, touching_sectors=[])
    record.update(kind="pending_remove", removed_at=request.epoch)
    return {"id": request.actor, "action": request.action, "display": request.epoch,
            "sector_prev": previous["id"] if previous is not None else 0, "sector_next": following}


@contextmanager
def scheduler(thinker, events):
    """Select a stock special slot for each pending visual effect."""
    from runtime.combat_route_lift_live import _VisitedRecords, retire_pending

    actor_words, run_thinkers = thinker.actor_words, thinker.run_thinkers

    def encode_record(record, config, states, phase, target):
        if is_effect(record) and record["kind"] == "pending_remove":
            require(phase == "start" and target is None and record["id"] == record["state"]["id"],
                    "Late effect must use the stock special slot")
            return {"id": record["id"], "strobe": 1}
        return actor_words(record, config, states, phase, target)

    def run(live, callback, *, program=None, **kwargs):
        program = thinker.ThinkerProgram() if program is None else program
        original = live["thinkers"]
        records = _VisitedRecords(original)
        retired, pending = {}, []
        evaluate = program.evaluate

        def reclaim():
            if pending:
                request = pending.pop()
                record = retire_pending(live, request)
                require(record["retired"], "Late effect still has an inbound thinker reference")
                records.retired += 1
                events.append(record | {"action": request.action, "display": request.epoch})

        def begin_batch(*args, **options):
            reclaim()
            return evaluate(*args, **options)

        def dispatch(request, state):
            record = state["thinkers"][str(request.actor)]
            if not is_effect(record):
                return callback(request, state)
            if record["kind"] == "pending_remove":
                require(not pending and request.action == "T_StrobeFlash" and request.source_state is None
                        and request.prior_state is None and record["removed_at"] < request.epoch,
                        "Late effect needs its deferred removal slot")
                selected = replace(request, action=puffs.REMOVE_ACTION)
                retired[request] = selected
                pending.append(selected)
                return thinker.CallbackResult()
            if request.action == puffs.UNLINK_ACTION:
                events.append(mark_pending(state, request))
                return thinker.CallbackResult(active=False)
            return callback(request, state)

        live["thinkers"] = records
        try:
            with patch.object(program, "evaluate", begin_batch):
                trace = run_thinkers(live, dispatch, program=program, **kwargs)
                reclaim()
                trace.callbacks[:] = [retired.get(request, request) for request in trace.callbacks]
        finally:
            original.clear()
            original.update(records)
            live["thinkers"] = original
        return trace

    with patch.multiple(thinker, actor_words=encode_record, run_thinkers=run):
        yield


def ticker_shape(pre, post, events):
    records = pre["thinkers"].copy()
    final = post["thinkers"]
    require(pre["next_thinker_id"] == post["next_thinker_id"], "Late visual effect unexpectedly changed the allocation cursor")
    for event in events:
        key = str(event["id"])
        old = records[key]
        require(is_effect(old) and event["display"] == pre["epoch"], "Late effect lifecycle owns a different record")
        if event["action"] == puffs.UNLINK_ACTION:
            after = final[key]
            require(old["kind"] == "mobj" and after["kind"] == "pending_remove" and after["removed_at"] == pre["epoch"]
                    and after["state"]["state"] == 0 and not after["state"]["touching_sectors"],
                    "Late effect unlink did not retain its pending slot")
            records[key] = old | {"kind": "pending_remove", "removed_at": pre["epoch"]}
        else:
            require(event["action"] == puffs.REMOVE_ACTION and old["kind"] == "pending_remove"
                    and old["removed_at"] < pre["epoch"] and event["retired"] and key not in final,
                    "Late effect did not retire at its original deferred slot")
            del records[key]
    require(records.keys() == final.keys(), "Unreceipted thinker change during late effect retirement")
    return pre | {"thinkers": records}


def native_snapshot(state, rows, point):
    pending = {key: row for key, row in state["thinkers"].items() if is_effect(row) and row["kind"] == "pending_remove"}
    observed = {row[2] for row in rows if row[:2] == ["FS_OTHER", point] and row[3] == "1"}
    require(pending.keys() <= observed, f"Native {point} pending late effects differ")
    links = carry.thinker_links(rows, point)
    require(all(tuple(row[field] for field in ("prev", "next", "references")) == links[int(key)]
                for key, row in pending.items()), f"Native {point} pending late-effect links differ")
    record = state | {"thinkers": {key: value for key, value in state["thinkers"].items() if key not in pending}}
    return record, [row for row in rows if not (row[:2] == ["TT_LINK", point] and row[2] in pending)]
