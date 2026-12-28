"""Streaming kernel dispatch with no observations of profile identity or cost.

A stage is a rectangular table. Each cell emits a kernel ID and the
row of the next stage. The first h requests select an initial row.
After the last real input, h single-column stages drain the queue.
"""

from pathlib import Path
from struct import Struct
import sys


HEADER = Struct("<BBB")
OFFSET = Struct("<I")
INDEX = Struct("<H")
TRANSITION = Struct("<BH")


class Dispatcher:
    def __init__(self, data):
        self.data = data
        self.n, self.h, self.size = HEADER.unpack_from(data)
        if not (0 <= self.h < self.n and self.size >= 1):
            raise ValueError("Invalid dispatch dimensions")
        self.base = HEADER.size+OFFSET.size*(self.n+1)
        self.reset()

    def reset(self):
        self.count = self.row = 0

    def offset(self, i):
        return OFFSET.unpack_from(self.data, HEADER.size+i*OFFSET.size)[0]

    def first(self, prefix):
        return INDEX.unpack_from(self.data, self.base+prefix*INDEX.size)[0]

    def transition(self, i, row, incoming):
        scale = self.size if i + self.h < self.n else 1
        position = self.offset(i)+(scale*row+incoming)*TRANSITION.size
        if not (0 <= incoming < scale and row >= 0 and
                position+TRANSITION.size <= self.offset(i+1)):
            raise ValueError("Transition outside the current stage")
        return TRANSITION.unpack_from(self.data, position)

    def feed(self, token):
        if self.count >= self.n or not 0 <= token < self.size:
            raise ValueError("Extra or invalid request")
        self.count += 1
        if self.count <= self.h:
            self.row = self.row*self.size+token
            return ()
        if self.count == self.h+1:
            self.row = self.first(self.row)
        index = self.count-self.h-1
        kernel, self.row = self.transition(index, self.row, token)
        result = [kernel]
        if self.count == self.n:
            for i in range(index+1, self.n):
                kernel, self.row = self.transition(i, self.row, 0)
                result.append(kernel)
        return tuple(result)


if __name__ == "__main__":
    dispatch = Dispatcher(Path(sys.argv[1]).read_bytes())
    for line in sys.stdin:
        for value in line.split():
            print(*dispatch.feed(int(value)), flush=True)
    if dispatch.count != dispatch.n:
        raise SystemExit("Incomplete request stream")
