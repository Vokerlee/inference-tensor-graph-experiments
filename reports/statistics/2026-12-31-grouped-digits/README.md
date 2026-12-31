# Is a separate column path still useful after splitting the matrix?

[Fixed comparison](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/1fdb6dd7c2fa17d581584d94dff71988c546321d/data/grouped-digits-20261231/README.md) · [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52870578446) · [Checker](../../../scripts/grouped_digits.py) · [TAESD](taesd.json) · [TAESDXL](taesdxl.json)

## Decision

Keep the four-bank column path against the two specified regular
geometries. On each of the 20 replayed decodes the simple local
rule uses fewer modeled ticks on the selected convolutions, even
if the groups get unlimited queues, free merging and the best of
the four tested layouts on every tap. Eliminating their queue
stalls alone cannot change the comparison. The pooled arithmetic
floor is lower than the column schedule on both checkpoints.
There is no proof of superiority over a fully flexible array.

## Input and execution boundary

The [earlier replay](../2026-12-31-ordered-repair/README.md) gives
the 20 W4/U4 convolution sites per decoder, the two-digit menu
and the four-bank repair charges. Keep those exact weights,
images, activation rounding and labels. These results change
the service model and the allowed regular program. They use no
additional quality samples. Every one of the 400 layer digests
and 20 unclipped output digests matches. Grouped digits are
recovered before multiplying, and the 83,230,720 integer sums
are checked separately in each of four layouts. The arithmetic
identity is verified independently of the calendars.

For each of 91,440 tap schedules per decoder, bypass panels
with every channel zero. Keep the 64 spatial destinations in
raster order. On the column route, issue the first digit, then
use a second issue unless the selected correction fits four
pending ticks. Write each complete result in order at the first
opportunity. This adds 51,316 and 53,883 ticks over the two
earlier independent completions before the preparation floor.
Charge two setup ticks and one register tick per tap.

On regular lanes, split 64 channels into four groups of sixteen
or eight groups of eight. Each group can issue a single shifted
digit independently. A zero subgroup emits a one-tick zero token.
Use either adjacent channels or round-robin assignment. Sixteen
entries of 64 signed 16-bit partial sums cost 2 KiB in both
geometries, with depth four or two per group. Reserve an entry
before issue and return it at common retirement. Add a binary
merge tree with one new sum per tick, charging two or three
stages and one register tick. These group queues and the column
path with two five-entry 32-bit queues (2,560 payload bytes)
have **different** storage and address costs.

For both routes, prepare the next tap while computing the current
one, allowing 72 ticks per tap for one 2 KiB kernel load and 64
panel classifications at known scales. Charge at least 72 ticks
even on the last tap. Initial fills plus scale and bias add
664,640 ticks per checkpoint. This is a new overlapping calendar.
Do not compare totals directly with the earlier serial staging
charge.

## Results

Ticks summed over ten image decodes in each column. The per-tap
oracle is allowed to change geometry and layout without cost.
Each bound chooses its own best layout.

| Model or relaxation | TAESD | TAESDXL |
|---|---:|---:|
| Proposed separate columns with one ordered write | 8,920,390 | 8,991,912 |
| Four groups, adjacent | 11,402,691 | 11,461,827 |
| Four groups, striped | 11,389,404 | 11,467,370 |
| Eight groups, adjacent | 11,027,356 | 11,015,828 |
| Eight groups, striped | 11,000,364 | 11,074,380 |
| Best finite group route per tap | 10,854,985 | 10,889,580 |
| Best group route with unlimited buffering and free merging | 9,970,407 | 10,045,547 |
| Best of finite groups and separate columns per tap | 8,920,377 | 8,991,912 |
| Perfect pooling across 68 columns with free zero subgroups, floor | 7,632,788 | 7,623,497 |
| Native U4 single issue, wider arithmetic | 7,248,320 | 7,248,320 |

The modeled reductions versus the finite and unlimited group
oracles are respectively **17.82% and 10.53%** on TAESD and
**17.43% and 10.49%** on TAESDXL. The column rule loses against
finite groups on nine tap schedules on TAESD and none on TAESDXL.
Having both routes and selecting freely saves at most 13 and zero
ticks respectively. This is weak support for adding a second
selectable datapath solely for these inputs.

With no queue limit, every group must still finish its own work
on each tap. Even removing all setup and delivery on that
competitor leaves 9,254,036 and 9,328,571 issue ticks, more than
the complete column totals. A permutation cannot change these
per-group totals. This comparison uses 64 dense columns versus
64 plus four correction columns. The final work floor instead
allows the groups to spend **all 68 columns**, skip zero subgroups
and pool across their boundaries within a tap. It is an optimistic
lower bound, not a calendar. The corresponding floors if even
the tap barriers and preparation are dropped are 6,624,824 and
6,502,232. A speedup at matched area or equal arbitrary scheduling
freedom does not follow.

## Depth and verification

Count of tap schedules meeting every unlimited prefix deadline
at the specified finite depth, out of 91,440.

| Arrangement | TAESD | TAESDXL |
|---|---:|---:|
| Four adjacent, depth four | 73,791 | 76,386 |
| Four striped, depth four | 74,142 | 76,430 |
| Eight adjacent, depth two | 9,290 | 8,419 |
| Eight striped, depth two | 9,866 | 9,146 |

For each layout the analytic minimum depth is checked by
the direct reservation recurrence at that depth and one below
when possible. A later retirement can catch up. Missing a
prefix is not the same as missing the final deadline. In
[the equal-work controls](controls.json) the two traces both
need 96 ticks with no limit, yet depth two gives 96 and 126.
The least depths preserving every prefix are two and seventeen.

Use the [workflow](../../../.github/workflows/grouped-digits.yml)
at `1fdb6dd7c2fa17d581584d94dff71988c546321d`, or follow its sparse checkout, input and
dependency steps and run `python -B scripts/grouped_digits.py`.
The [environment](environment.txt) and [host](cpu.txt) describe the
CPU verifier only. Results include per-layer and per-image counts.
The prefix_depth fields sum minimum depths over tap schedules.
Work fields count two-bit input columns before multiplying by 64
output rows. Reopen for a physical implementation of pooled
service, a change to the digit menu or measured costs of independent
banks, reconfiguration, adder throughput and clock frequency.
