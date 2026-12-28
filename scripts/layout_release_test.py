"""Audit every possible flag release and rival path for the recorded calendars."""

from itertools import product
import json

from layout_advance import datasets
from layout_lookahead import offline
from layout_release import FLAGS, Release


def audit(game, calendar):
    controller = Release(game, calendar)
    layers, end, start = game
    active = {(start, start, 0): 0}
    count = 0
    published = set()
    for i, batch in enumerate(controller.due):
        for j, b in batch:
            assert j >= i+1 and (j, b) not in published
            published.add((j, b))
        assert all((i+1, b) in published for b in range(controller.width))
        future = {}
        for (p, r, saved), prior in active.items():
            for new in product((0, 1), repeat=len(batch)):
                bits = controller.publish(i, saved, new)
                action = controller.choose(i, p, bits)
                m = bits >> (controller.width*i) & controller.mask
                assert (action.price, action.layout, action.implementation) in layers[i][p][m]
                rest = bits ^ (m << (controller.width*i))
                for cost, f, _ in layers[i][r][m]:
                    key = (action.layout, f, rest)
                    diff = prior + action.price - cost
                    future[key] = max(future.get(key, diff), diff)
                count += 1
        active = future
    assert len(published) == controller.n*controller.width
    assert all(saved == 0 for _, _, saved in active)
    worst = max(v+end[p]-end[q] for (p, q, _), v in active.items())
    assert worst == 0
    return controller, count


def feed(controller, word):
    def answer(i, fields):
        return [word[j-1] >> b & 1 for j, b in fields]

    actions = list(controller.emit(answer))
    best, _ = offline(controller.layers, controller.terminal, controller.initial, word)
    assert sum(a.price for a in actions)+controller.terminal[actions[-1].layout] == best
    return actions


def main():
    calendars = json.loads(FLAGS.read_text())
    for name, profiles in datasets():
        if len(profiles) != 1:
            continue
        calendar = calendars[name]
        ctl, count = audit(profiles[name], calendar)
        print(name, "verified", count, "transitions with zero excess")
        for claim in calendar["witnesses"]:
            left, right = [feed(ctl, w) for w in claim["words"]]
            cut = claim["cut"]-1
            assert left[cut].layout != right[cut].layout
        if name == "axis-1-1":
            assert ctl.due[3] == ((4, 0), (4, 1), (4, 2), (5, 0))
            assert ctl.due[4] == ((5, 1), (5, 2))
            late = Release(profiles[name], dict(calendar, deadlines=[]))
            for w in calendar["witnesses"][0]["words"]:
                try:
                    feed(late, w)
                except ValueError as exc:
                    assert str(exc) == "insufficient precision information at block 4"
                else:
                    raise AssertionError("an indispensable early flag went unnoticed")


if __name__ == "__main__":
    main()
