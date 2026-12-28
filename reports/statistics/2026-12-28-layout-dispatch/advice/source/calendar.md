# Five bytes with a bounded sender

[Full-word producer](../bytes.md) · [Results and witnesses](calendar.json) · [Replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52292759791)

Each ResMLP block requests three precision flags. Five bytes must carry
all twelve requests and allow exact kernel selection. Choose any five
distinct transfer times before blocks, fixed across words. At transfer
time t, the producer knows through request min(12,t+h). A raw scheme
places each flag once in a fixed position by its own block. The other
four bits may be any functions of the observed requests. A joint code
can replace any bit. Both endpoints know the same additive price table.

| Two-thread profile | Minimum h, joint | One attaining calendar | Minimum h, raw | One attaining calendar |
|---|---:|---|---:|---|
| A | **3** | 1, 3, 6, 7, 9 | **4** | 1, 3, 5, 7, 9 |
| B | **3** | 1, 3, 5, 8, 10 | **3** | 1, 3, 5, 8, 10 |

This is a difference of one future request on A with the same five
transfers and zero delay benefit on B. There is no latency measurement.
A reader able to fetch the complete descriptor immediately has no
reason to impose this transfer constraint.

## Lower bounds

Before block 1 one byte is mandatory. Of the 330 ways to choose four
more transfer times, keep only those satisfying both conditions at
every cut i. At least 3i bits must have arrived. For each pair in the
[flag evidence](../../advance/advance.json) with disjoint optimal exits
at i, the last transfer by i must see the first differing request.
No calendar passes at h=2. At h=3, profile A requires transfers at
6 and 7 to observe requests 9 and 10. Cuts 9 and 10 require another
transfer at 9. Request 6 must be seen by cut 5, and cut 3 needs nine
bits. This leaves only block 3 for the second transfer.

Thus cuts 2 and 5 receive 8 and 16 bits. At cut 2 at least one of
flags 6, 7 and 8 (numbered from zero) is absent beside the six due.
At cut 5 at most one auxiliary bit fits beside the 15 due flags.
The absent earlier flag forces a hint by 2, leaving no room for
flag 15 by 5. The triples in the results show the obstruction.
For any of those early flags a, use the listed word and the two
words formed by separately flipping a and 15. Flipping a reverses
the exit at 2. Flipping 15 preserves that exit but reverses the exit
at 5. The three words need different auxiliary strings by 5.
One bit is insufficient even with full-word auxiliary functions.

## A constructive two-byte prefix

Write the requests as octal digits. For profile A classify the third and
fourth digits (a,b) into three groups of 27, 27 and 10. Class 0 consists
of a in {2,4,6} or a=0 with b in {2,4,6}. Split the rest in lexical
order after 27 pairs. The first byte represents the first two requests
and the class, using 64 × 3 values. The exit after block 2 is 1 exactly
when the second digit is 1, or is 0 and the class is nonzero.

The second byte encodes the pair's index within its class and one of
nine possibilities for (request 5, exit 5). Only request 0 admits
both exits, request 1 has exit 1, and all others have exit 0.
This uses at most 27 × 9 values. The exit is computed using the first
six requests. For each fixed pair of initial requests exactly 560
distinct outputs (requests 3 to 5 and exit 5) occur. This forces
at least three first symbols for every initial pair. Thus 192 first
symbols are necessary as well as sufficient. A full table indexed by
six requests is unnecessary.

## The remaining transfers

At each nonfinal transfer send the next seven raw flags and one bit
specifying the optimal exit just before the next transfer. Send the
remaining flags in the final byte. Use this rule after the first five
requests on A at h=3, or from the beginning in each raw construction.
For every group, decode its requests and find a shortest path from
the previous exit to the specified one. The final group includes
restoration. Strict uniqueness of the specified exits ensures these
paths concatenate to an optimum.

Run `python -B -S scripts/layout_byte_sender.py reports/statistics/2026-12-28-layout-dispatch/advice/source/calendar.json`
from the experiment root. This checks all 262,144 six-request
observations of the encoder. It covers the longer words symbolically
by propagating both extreme continuation costs through the observed
suffix and checking every reachable normalized prefix state. It
also verifies all the raw-flag conflicts against both optimal path
sets and reconstructs the recorded calendars.
