"""Disable optional INT8 opportunities in an already bound dispatch table.

Positions are one-based. Cleared votes may only belong to positions
where the incumbent always issues zero. A new veto there leaves the
reference unchanged. There is no need to remeasure or resynthesize.
"""
from layout_feedback_table import compile_study


def protect(blob, plan, positions):
    """Replace both responses at each protected depth by the veto response."""
    if len(blob) % 6 or not blob:
        raise ValueError("incomplete table")
    allowed = {i for i, mask in enumerate(plan, 1) if mask == 0}
    positions = set(positions)
    if not positions <= allowed:
        raise ValueError("the incumbent must be zero at every protected block")
    out = bytearray(blob)
    frontier = {0}
    seen = set()
    for i in range(1, len(plan)+1):
        if seen & frontier or not frontier:
            raise ValueError("expected a layered dispatcher")
        seen.update(frontier)
        next_states = set()
        for state in frontier:
            j = 6*state
            if state == 255 or j+6 > len(blob) or blob[j] != 0:
                raise ValueError("invalid veto state")
            if i in positions:
                out[j+3:j+6] = blob[j:j+3]
            next_states.update((out[j+2], out[j+5]))
        frontier = next_states
    if frontier != {255}:
        raise ValueError("invalid terminal")
    return bytes(out)


def study(threads=2):
    game, plan, versions = compile_study(threads=threads)
    out = dict(versions)
    for mode in ("matched", "feedback"):
        out[mode+"_protected"] = protect(versions[mode], plan, [12])
    # A simpler fixed control permitted when the 24-profile requirement
    # is dropped. It gives no guarantee on the other 22 profiles.
    other, _, narrow = compile_study(threads=threads, scope="primary")
    assert game == other
    out["narrow"] = narrow["fixed"]
    return game, plan, out
