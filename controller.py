"""A host-side boundary for choosing one action from the last accepted frame."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AcceptedFrame:
    tic: int
    state_id: str
    image: bytes


def step(frame, allowed, choose, submit):
    """Choose once and advance through the runner's normal accepted-state interface.

    choose(frame, action_labels) returns one label. submit(parent_id, packet)
    waits for a verified successor and raises if the parent is stale.
    """
    if not allowed:
        raise ValueError("The current build has no allowed actions")
    reply = choose(frame, tuple(allowed))
    action = reply.strip() if isinstance(reply, str) else None
    if action not in allowed:
        raise ValueError("Controller must return exactly one allowed action")
    packet = allowed[action]
    if not isinstance(packet, bytes) or len(packet) != 4 or packet[0] == 0x80:
        raise ValueError("Expected a four-byte short-tic command")
    successor = submit(frame.state_id, packet)
    if successor.tic != frame.tic + 1 or successor.state_id == frame.state_id:
        raise ValueError("Runner did not return the next accepted frame")
    return successor
