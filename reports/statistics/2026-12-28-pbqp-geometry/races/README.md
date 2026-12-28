# Which order information can a solver reuse?

[Exact search versus coordinate beams on a fresh fit](beams/README.md)

[Joint minima for orders, live states and workers](cutoffs/README.md) ·
[Protection on unseen counts](fallback/README.md) ·
[Minimum worker counts with pause and resume](schedules/README.md) ·
[Minimum portfolios for a per-graph guarantee](coverage/README.md)

Compare three regimes at the same integer objective. A graph may be
scheduled with one fixed order, several independent orders in parallel,
or one order determined by its actual label geometry. The strongest
static library control selects its winner retrospectively on each graph.
The value of extra information depends on the set of permitted orders.

## What is proved

For the strict-local-minimum family in the paper, the distinguished
vertex at position k costs exactly W(k) = 2^k − 1 + n − k expansions.
The lower bound stays negative until that vertex is fixed and is
nonnegative afterwards. Zero-first depth-first search takes one path
to zero and otherwise expands only the levels preceding the vertex.

For p independent fixed orders per race and b bits visible before
order selection, there are at most q = p·2^b available orders. Their
first t positions cover at most qt vertices. Assigning vertices
cyclically to these q lists attains this bound. Hence in the worst
case the optimal expansion round count is W(ceil(n/q)). With shared
randomness the exact minimax expectation is the average of W(ceil(j/q))
for j = 1,...,n. To see the lower bound sort first positions over all
vertices and fix the coins. A uniform random permutation before the
cyclic assignment attains the average for every vertex.

The metric is available to each search **after** its order has been
fixed. Setup, cooperation, adaptive ordering and decomposition of a
common search tree are outside this model. A hint identifies which
set of orders to run, not the residual vectors. The result is not a
general lower bound on PBQP. The [rational check](../../../../scripts/pbqp_separation.py)
includes every position at n = 7 through 12 and enumerates all relative
permutations for two orders at n = 7 through 9. [Run 52212577574](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52212577574).

## Does the choice transfer to decoder graphs?

The [compact pilot](../../../../scripts/pbqp_order_race.py) fixes 32
permutations before measuring any work. The first 18 start at each
of nine positions and traverse cyclically in either direction. The
remaining 14 are distinct pseudorandom orders (seed 4137). For each
graph and order count expanded proper prefixes including the root.
The ideal race charges the minimum over its participants. The reported
sum is across graphs, with no charge for idle slots, preprocessing or
cancellation. Search starts from the same descent answer and reprices
the final assignment. All comparisons retain the full three costs
and 27 labels of the reference.

On 33 development graphs each, volume required 456,468 and 363,104
expansions. The best group of four fixed orders in hindsight needed
685,041 and 327,515 ideal rounds. The signs differ. The timed comparison
below uses those development groups, without a claim about transfer.

In the [complete comparison](../../../../scripts/pbqp_order_transfer.py)
we change all eight calibration images, price all 2,112 output-channel
graphs per model and freeze the library and the rule. The 66 development
positions are present with new inputs. For group sizes 1, 2 and 4 we
try every subset of that size on the **new** graphs and report the
lowest summed rounds. This favors the static alternatives. At size
32 even the best order may differ from graph to graph.

| Order rule | TAESD3 | TAEF1 |
|---|---:|---:|
| Physical sequence | 157,190,450 | 79,147,609 |
| Best one of 32 for the whole decoder | 91,796,042 | 49,046,348 |
| Best one of 32 per layer | 87,128,250 | 43,916,921 |
| Best two-way race for the decoder | 48,741,349 | 26,946,914 |
| Best four-way race for the decoder | 36,702,508 | 21,569,342 |
| All 32 in an ideal race | 29,092,538 | 17,223,025 |
| Five-bit index by weighted volume | 43,014,070 | 27,651,433 |
| Earlier mean score for this layer | 77,350,016 | 37,000,406 |
| Same channel, earlier calibration | 90,599,373 | 49,944,274 |
| Preceding channel in this layer | 110,894,533 | 68,332,736 |
| Decreasing volume on the current graph | 25,026,082 | 16,265,266 |

The five-bit choice maximizes the sum of the current nine volume scores
weighted from 9 at the first position to 1 at the last. It selects a
single permutation in the **same** library, with ties going to the first
index. It loses to the best four-way race on both models. Sorting scores
without this restriction can choose any of 9! orders. Its advantage
over the library includes that additional freedom.

Compared with the best of 32 on each graph, sorting current scores
wins on 1,376 and 1,387 graphs and loses on 733 and 721. It wins on
23 and 21 layers by summed work, respectively. It also has larger
maximum counts (532,762 and 350,644 against 395,356 and 327,021).
There is no uniform dominance. These tests do not rule out a better
static library.

The shifted control preserves the multiset of orders within each
layer. Graph r takes the order of graph (r − 1) mod 64. Current orders
improve summed counts on every layer against this control and against
the corresponding channel from the earlier calibration. Only two
orders on TAESD3 and one on TAEF1 are unchanged across calibrations.
The two fits have different proposal sets, inputs and prices. These
checks isolate how well orders match the new tasks. They cannot
attribute all differences to one producer operation.

[Development](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52213006417)
· [TAESD3](taesd3/race.json) · [TAEF1](taef1/race.json)
· [All channels](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52213241170)
· [TAESD3](taesd3/races.json) · [TAEF1](taef1/races.json)

## What changes when the workers actually run?

We used the same archived 33 compact graphs per model on AMD EPYC
9V74 hosts. After one warm-up, we shuffled six methods within each
of 15 measured rounds. Setup includes reading arrays in memory,
decoding the Gram blocks and preparing every guide. Native time includes
the descent bound, integer corrections, search and synchronization.
The execution starts with the graph and its compact record. No network
evaluation, disk access or decoder fitting is timed.

The [OpenMP implementation](../../../../scripts/pbqp_pivot.cpp) maintains
one winner per graph. It queues (graph, order) pairs contiguously by
graph. Each task has its own incumbent. The first completed proof after
score verification claims the graph. The remaining traversals check for
cancellation at entry and every 128 expansions. The scheduler may start
another graph as soon as a worker is free. All results, including the
original label tie rule, matched the reference.

| Rule | TAESD3 search / total ms | TAEF1 search / total ms |
|---|---:|---:|
| One static order | 16.736 / 21.114 | 9.861 / 14.422 |
| Two static orders | 21.389 / 31.524 | 10.613 / 21.434 |
| Four static orders | 34.641 / 51.984 | 19.416 / 37.291 |
| Trace | 10.565 / 17.211 | 6.827 / 13.974 |
| Volume | 6.716 / 12.335 | 6.028 / 11.308 |
| Volume, one worker | 16.132 / 20.820 | 13.519 / 18.737 |

Times are medians for the complete batch. Except for the last row,
four workers shared all tasks. The single-order schemes allocate each
graph to one worker. The ideal winner counts omit the work of the
other tasks. With four orders on TAEF1 the median total number of
expansions was 1,302,537. The median for just the winners was 327,529.
The difference from the ideal 327,515 is possible because the first
worker to finish need not minimize the expansion count.

The four-way race took more time than volume in all 15 rounds on
both models. The median of paired total-time ratios (race / volume)
was 4.298 and 3.297. Against the best fixed single order the corresponding
ratios were 1.729 and 1.242, with the fixed alternative faster in zero
and two rounds. Trace was faster than volume in zero and three rounds.
For volume alone, changing from one to four workers gave median paired
ratios of 2.392 and 2.238 in search or 1.685 and 1.665 including setup.
The racing strategies use more factors and duplicate some preparation.
The purpose is batch throughput. We do not infer the best schedule
for an isolated graph.

[Native driver](../../../../scripts/pbqp_native_race.py)
· [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52213828557)
· [TAESD3](taesd3/native.json) · [TAEF1](taef1/native.json)

### Reproduce

From the repository root with Python 3.12 and NumPy 2.5.4, use the
[compact build](../compact/README.md#replay-without-neural-network-dependencies).
Both scripts read the saved samples without neural network dependencies.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for model in taesd3 taef1; do
    python3 -B scripts/pbqp_order_race.py "$model"
    mv race.json "$model-race.json"
    python3 -B scripts/pbqp_native_race.py "$model"
    mv native.json "$model-native.json"
done
```

OpenMP team sizes are set explicitly in the solver. Each directory
has a pilot and native environment log. Files named cpu.txt, compiler.txt
and environment.txt describe the full transfer workflow. The
[full-input workflow](../../../../.github/workflows/pbqp-order-transfer.yml)
pins the decoder and both groups of photographs. In races.json the
array `counts[order][channel]` is stored for each of the 33 layers.
A positive net in the paired comparison means volume saved expansions.
