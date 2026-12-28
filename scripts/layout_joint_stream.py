"""Jointly encode the precision requests and enough context to choose a kernel.

Each incoming bit prefix determines all earlier requests and a single
optimal path to one current layout. A state can branch into q choices
when the next packet has q possible values. Different requests must use
disjoint choices. The sender knows the entire word.
"""

from layout_advice import Need, divide, demand


def demand_after_packet(children, width):
    """Integer supplies needed before the packet, with one slot per child path."""
    counts = [demand([(parents, need)]) for parents, need in children]
    q = 1 << width
    def slots(total):
        return (total+q-1)//q
    a = slots(sum(x.left for x in counts))
    b = slots(sum(x.right for x in counts))
    k = slots(sum(x.total for x in counts))
    return Need(a, b, max(a+b, k))


def widths(n, bits, early, extra=0):
    """Fixed-rate stream with early bits charged against its final length."""
    total = n*bits + extra
    offsets = [0]+[min(total, i*bits+early) for i in range(1, n+1)]
    if not 0 <= extra <= early or offsets[-1] != total:
        raise ValueError("invalid bit budget")
    return [b-a for a, b in zip(offsets, offsets[1:])]


class JointStream:
    def __init__(self, base, packets):
        self.base = base
        self.packets = tuple(packets)
        if len(packets) != len(base.steps):
            raise ValueError("one packet per block required")
        self.need = [{} for _ in range(len(packets))] + [base.needs[-1]]
        for i in reversed(range(len(packets))):
            for u, row in base.steps[i].items():
                children = [(parents, self.need[i+1][v]) for v, parents, _ in row]
                self.need[i][u] = demand_after_packet(children, packets[i])
        self.count = self.need[0][base.root].total
        self.root = base.root, tuple(self.count if p == base.start else 0 for p in (0, 1))

    def children(self, depth, node):
        """Map each (parent layout, rank, packet) to a child and kernel."""
        if self.count != 1:
            raise ValueError("cannot encode all requests on this calendar")
        u, pool = node
        capacity = 1 << self.packets[depth]
        room = [capacity*x for x in pool]
        offsets = [0, 0]
        row = self.base.steps[depth][u]
        costs = [self.need[depth+1][v] for v, _, _ in row]
        groups = [demand([(parents, child)])
                  for (_, parents, _), child in zip(row, costs, strict=True)]
        # First protect the forced counts for every child, then fill freely.
        extra = room[0] - sum(x.left for x in groups)
        children = []
        for (v, parents, kernels), demand_v, group in zip(row, costs, groups, strict=True):
            take = min(extra, group.total-group.left-group.right)
            extra -= take
            first = group.left+take
            supplied = first, group.total-first
            dest, flow = divide(supplied, parents, demand_v)
            links = []
            for p in range(2):
                for f in range(2):
                    for step in range(flow[p][f]):
                        rank, symbol = divmod(offsets[p], capacity)
                        child = step + (flow[0][f] if p else 0)
                        links.append(((p, rank, symbol), (f, child), kernels[p, f]))
                        offsets[p] += 1
            children.append(((v, dest), links))
        assert all(x <= y for x, y in zip(offsets, room))
        return children

    def encode(self, word):
        if len(word) != len(self.packets):
            raise ValueError("wrong number of masks")
        node = self.root
        history = []
        for i, mask in enumerate(word):
            node, links = self.children(i, node)[mask]
            history.append(links)
        key = node[1].index(1), 0
        packets = []
        for links in reversed(history):
            (p, r, value), = [src for src, dst, _ in links if dst == key]
            key = p, r
            packets.append(value)
        assert key == (self.base.start, 0)
        return tuple(reversed(packets))

    def decode(self, packets):
        node = self.root
        key = self.base.start, 0
        for i, value in enumerate(packets):
            src = (*key, value)
            choices = [(child, dst, m, k) for m, (child, links) in enumerate(self.children(i, node))
                       for parent, dst, k in links if parent == src]
            if len(choices) != 1:
                raise ValueError("unassigned packet")
            node, key, mask, kernel = choices[0]
            yield mask, kernel, key[0]
