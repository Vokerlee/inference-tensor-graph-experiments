"""Exclude 443 preserved static finishes at the optimal five-worker ratio.

At every cut an order can receive at most one expansion per round.
Represent cumulative service by lower and upper bounds. A target stays
possible only if a single order can meet its demand at every cut.
"""

from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sys

from pbqp_preserve_check import load, requirements


def bits(mask):
    while mask:
        pivot = mask & -mask
        yield pivot.bit_length()-1
        mask ^= pivot


class Threshold:
    """Map a level to all targets an order can still cover at one cut."""

    def __init__(self, demands):
        groups = {}
        for i, level in demands:
            groups[level] = groups.get(level, 0) | (1 << i)
        self.keys = sorted(groups)
        self.masks = [0]
        for k in self.keys:
            self.masks.append(self.masks[-1] | groups[k])

    def covered(self, value):
        return self.masks[bisect_right(self.keys, value)]


class Certificate:
    def __init__(self, hard, soft, cuts):
        self.hard = (1 << len(hard))-1
        self.soft = ((1 << len(soft))-1) << len(hard)
        self.cuts = tuple(cuts)
        assert min(cuts) > 0 and sorted(set(cuts)) == list(cuts) and 7266 in cuts
        self.jobs = []
        for deadline, options in (*hard.values(), *soft.values()):
            self.jobs.append({j: tuple(max(0, min(w, t+w-deadline)) for t in cuts)
                              for j, w in options.items()})
        self.index = []
        for j in range(32):
            rows = {i: event[j] for i, event in enumerate(self.jobs) if j in event}
            self.index.append([Threshold((i, r[k]) for i, r in rows.items())
                               for k in range(len(cuts))])
        self.stats = Counter()
        self.cases = []
        self.labels = list(hard) + list(soft)

    def candidates(self, order, supply):
        possible = self.hard | self.soft
        for threshold, level in zip(self.index[order], supply):
            possible &= threshold.covered(level)
            if not possible:
                break
        return possible

    def propagate(self, lower):
        """Force single winners until stable. No optimizer assumptions."""
        self.stats["nodes"] += 1
        if self.stats["nodes"] > 48000:
            raise RuntimeError(f"search budget exhausted {self.stats}")
        spare = [4*t-sum(column) for t, column in zip(self.cuts, zip(*lower))]
        if min(spare) < 0:
            self.stats["capacity"] += 1
            return
        guaranteed = possible = duplicate = 0
        groups = []
        for j, lo in enumerate(lower):
            ceiling = [min(h, l+s) for h, l, s in zip(self.cuts, lo, spare)]
            # Cumulative service cannot decrease or grow faster than time.
            for k in range(1, len(ceiling)):
                ceiling[k] = min(ceiling[k], ceiling[k-1]+self.cuts[k]-self.cuts[k-1])
            for k in reversed(range(len(ceiling)-1)):
                ceiling[k] = min(ceiling[k], ceiling[k+1])
            if any(l > h for l, h in zip(lo, ceiling)):
                self.stats["bounds"] += 1
                return
            part = self.candidates(j, ceiling)
            groups.append(part)
            duplicate |= possible & part
            possible |= part
            guaranteed |= self.candidates(j, lo)
        if self.hard & ~possible:
            self.stats["required"] += 1
            return
        more = lower.copy()
        for j, mask in enumerate(groups):
            req = mask & self.hard & ~duplicate & ~guaranteed
            if req:
                more[j] = tuple(map(max, zip(more[j], *(self.jobs[i][j] for i in bits(req)))))
        if more != lower:
            self.stats["forced"] += 1
            return self.propagate(more)
        return lower, possible & self.soft, guaranteed, groups

    def assign(self, state, i):
        """Every schedule that keeps target i occurs in at least one branch."""
        lo, _, _, groups = state
        for j, need in self.jobs[i].items():
            if groups[j] & (1 << i):
                more = lo.copy()
                more[j] = tuple(map(max, lo[j], need))
                result = self.propagate(more)
                if result:
                    yield result

    def prove(self, state, keep, allowed):
        """Exclude all solutions retaining at least 443 allowed targets."""

        lo, poss, fixed, groups = state
        poss &= allowed
        if poss.bit_count() <= 442:
            self.stats["proved"] += 1
            return
        repeated = union = 0
        for g in groups:
            repeated |= union & g
            union |= g
        # Of the targets with one possible winner, at most slack may
        # be dropped. Their (slack+1)-st largest demand is compulsory.
        slack = poss.bit_count()-443
        compelled = lo.copy()
        for j, g in enumerate(groups):
            sole = poss & g & ~repeated & ~fixed
            if sole.bit_count() > slack:
                cols = zip(*(self.jobs[i][j] for i in bits(sole)))
                compelled[j] = tuple(max(x, sorted(c, reverse=True)[slack])
                                     for x, c in zip(lo[j], cols))
        if compelled != lo:
            trial = self.propagate(compelled)
            if trial:
                self.prove(trial, keep, poss)
            return
        # The stored 442 are only a search heuristic. Try exchanging
        # other targets first. No winner in that schedule is imposed.
        optional = poss & ~keep & ~fixed
        if not optional:
            optional = poss & ~fixed
        if not optional:
            needed = self.hard & ~fixed
            if not needed:
                raise AssertionError("an assignment survived the lower test")
            i = min(bits(needed), key=lambda i: sum(bool(g & (1 << i)) for g in groups))
            for child in self.assign(state, i):
                self.prove(child, keep, poss)
            return

        # If every winner rules out the target count, ignore that target.
        # Otherwise keep every surviving branch as well as the option of
        # dropping the target. Scores affect only search order.
        choices = []
        for i in bits(optional):
            nexts = [x for x in self.assign(state, i) if (x[1] & poss).bit_count() >= 443]
            if not nexts:
                poss &= ~(1 << i)
                if poss.bit_count() <= 442:
                    self.stats["proved"] += 1
                    return
            else:
                score = sum((x[1] & poss).bit_count()-442 for x in nexts)
                choices.append((score, i, nexts))
        if not choices:
            self.prove(state, keep, poss)
            return
        _, i, nexts = min(choices)
        for t in nexts:
            self.prove(t, keep, poss)
        self.prove(state, keep, poss & ~(1 << i))

    def seed(self, hard, graph_ids):
        # A feasible schedule has to cover these graphs even when we
        # only inspect its cumulative service at the single tight cut.
        cut = 7266
        rows = []
        for g in graph_ids:
            if g in hard:
                deadline, options = hard[g]
                rows.append([(j, max(0, w-max(0, deadline-cut)))
                             for j, w in options.items()])
        rows.sort(key=lambda r: (len(r), -min(w for _, w in r)))
        for g, (deadline, options) in hard.items():
            if g in graph_ids:
                continue
            row = [(j, max(0, w-max(0, deadline-cut))) for j, w in options.items()]
            if min(w for _, w in row):
                rows.append(row)
        seen = set()
        seeds = set()

        def walk(i, used):
            if (i, used) in seen:
                return
            seen.add((i, used))
            if i == len(rows):
                seeds.add(used)
                return
            if any(used[j] >= w for j, w in rows[i]):
                walk(i+1, used)
                return
            for j, w in rows[i]:
                new = used[:j]+(w,)+used[j+1:]
                if sum(new) <= cut*4:
                    walk(i+1, new)

        walk(0, (0,)*32)
        assert seeds
        print("cut", len(seen), "states", len(seeds), "service vectors")
        for seed in sorted(seeds):
            lower = [tuple(max(0, w-max(0, cut-t)) for t in self.cuts) for w in seed]
            result = self.propagate(lower)
            if result:
                self.cases.append(result)

    def verify(self, preserved):
        joint = 0
        for _, possible, _, _ in self.cases:
            joint |= possible
        print("cut deadline losses", len(self.cases),
              sorted((self.soft & ~p).bit_count() for _, p, _, _ in self.cases), flush=True)
        print("cut individual", (self.soft & ~joint).bit_count(), self.stats, flush=True)
        keep = sum(1 << i for i in bits(joint) if self.labels[i] in preserved)
        assert keep.bit_count() == len(preserved) == 442
        unresolved = joint & ~keep
        left = 0
        for state in self.cases:
            for i in bits(unresolved & state[1] & ~left):
                if any(self.assign(state, i)):
                    left |= 1 << i
        print("individually excluded at least", (self.soft & ~(keep | left)).bit_count())
        assert (keep | left).bit_count() == 497
        for result in self.cases:
            self.prove(result, keep, keep | left)
        print("443 excluded", self.stats)
        return {self.labels[i] for i in bits(keep | left)}


def verify(path):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    record = json.loads(path.read_bytes())
    hard, soft = requirements(load(), record)
    core = json.loads(path.with_name("minimax.json").read_bytes())["5"]["core"]
    assert len(record["history"][-1][0]) == 18
    proof = Certificate(hard, soft, record["history"][-1][0])
    proof.seed(hard, core["graphs"])
    return proof.verify(record["preserved"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
