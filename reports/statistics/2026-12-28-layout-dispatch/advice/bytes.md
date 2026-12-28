# Optimal dispatch from a five-byte descriptor

[Request coding](README.md) · [Byte results](bytes.json) · [36 conflict certificates](cubes.json)

A producer knows twelve three-bit requests and the same two-layout price
table as the consumer. The consumer must recover the current request and
commit to a kernel on an optimal route at each block. It reads one byte
before blocks 1, 3, 5 and 7. We vary the arrival of the fifth byte.

| Last byte before block | Minimum first alphabet in the hardest chain | Universal joint code | Fixed raw positions plus arbitrary hints on ResMLP 2 A |
|---:|---:|---|---|
| 10 | 128 | yes | feasible |
| 11 | 256 | yes | impossible |
| 12 | 1,152 | no | impossible |

For an alphabet of size M and packet widths b[i], set B[n] = 1.
For i from n through 2 put B[i-1] = 2 + floor((M B[i] - 2) / 2^b[i]).
The first packet needs M B[1] distinct symbols in the worst case.
The two forced demands have sum at most M B[i]. The sum of their
rounded-up quotients is maximal for the split (1, M B[i] - 1).
The [extremal chain](../../../../../scripts/layout_joint_bound.py)
attains this split recursively. Both ends can adapt their code to the
price table. With the last byte delayed to 12, even the first eleven
requests alone would require 33 bits by block 11.

## Strong comparison

A systematic code assigns fixed positions to all 36 original flags in any
order. Each appears by its own block. The four remaining bits are arbitrary
functions of the entire word. For delivery at 10 partition the blocks at
2, 4, 6, 9 and 12. Send each group of requests and the desired exit of
each nonfinal group by its start. The cumulative requirements are 7, 14,
21, 31 and 40 bits. A shortest path between the prescribed boundaries
suffices within each group. This works for any prices.

For delivery at 11 we use only the recorded ResMLP 2 A table. Number
the flags from zero, low bit first within each request. By cuts 2, 6 and
10 at most 8, 24 and 32 bits have arrived respectively.

1. For each of flags 6, 7 and 8 there is a pair differing only there
   with opposite forced exits at 2. At most two future flags fit beside
   the six due bits. At least one hint must therefore arrive in byte one.
2. At most five future flags can now be present by cut 6 and one by cut
   10. Choose a missing flag from each of the groups {6,7,8}, {18,...,23}
   and {30,31} at the corresponding cut.
3. For each of the 36 possible triples, the certificate lists a base word
   and at least five variants differing only on those three flags. Member
   indices encode which flags to flip, first axis most significant.
   Every pair forces disjoint optimal exits at the cut preceding its
   earliest varying group. The raw bits received by that cut agree.
   The hint strings received through cut 10 must therefore all differ.
   Only two hints fit beside the first 30 raw flags, allowing four strings.

The [independent verifier](../../../../../scripts/layout_byte_conflicts.py)
prices all paths by forward and backward dynamic programming and checks
every pair. It needs no particular tie-breaking rule. The lower bound
does not apply if raw positions depend on the word or if requests need
not be recovered at their own blocks.

## Implementation cost

With the final byte at 11 the [joint decoder](../../../../../scripts/layout_joint_bytes.py)
covers all 68,719,476,736 words per profile by symbolic verification. For
2 A and 2 B it reproduces 64 of 64 archived physical routes each. The
direct tables take 49,653 and 45,936 bytes respectively. These are
implementation costs, not lower bounds. No new inference timing follows
from the shift of one byte by one block. The result is relevant only when
the interface actually restricts the read schedule.

From the experiment repository root, use Python 3.12 without optimization.

```sh
dir=reports/statistics/2026-12-28-layout-dispatch/advice
python -B -S scripts/layout_joint_bytes.py "$dir/bytes.json"
python -B -S scripts/layout_byte_conflicts.py "$dir/cubes.json"
```

Checks 19 and 20 in the [verification archive](../../../../../docs/verification-archives.md)
run these commands. The first also tests 64 small packet calendars and
a separate parity construction independent of measurement.
