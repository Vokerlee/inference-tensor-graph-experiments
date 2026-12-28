# Complete tests for the emitted kernel table

[Minimum messages](../README.md) · [Test generator](../../../../../../scripts/layout_suite.py) ·
[CPU execution](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52272067782) ·
[Offline verification](../../../../../../docs/verification-archives.md)

Each valid lookup of a packed initial-message dispatcher is identified by
block, state and precision request. Testing every message can miss many
lookups. A legal test starts at one message and runs to completion.
Coverage here includes all entries on accepted paths. It excludes invalid
messages, faults in the encoder and the numerical behavior on other inputs.

| Table | Initial messages | Entries covered by the original witnesses | All valid entries | Minimum complete plans |
|---|---:|---:|---:|---:|
| ResMLP 1 A | 1 | 12 | 96 | 8 |
| ResMLP 1 B | 2 | 17 | 129 | 20 |
| ResMLP 2 A | 64 | 284 | 2,298 | 664 |
| ResMLP 2 B | 64 | 252 | 2,661 | 1,056 |
| MobileNetV2, each of four profiles | 1 | 16 | 64 | 4 |
| Sum over distinct tables | 135 | 629 | 5,440 | 1,764 |

## Certificate

The decoder is an acyclic graph. Each lookup is a directed arc, including
parallel arcs for distinct requests. A common source has one edge to each
message, and every valid message allows at least one complete test.
Following [minimum-flow testing](https://arxiv.org/abs/1809.08446),
require one unit on each arc. Start with complete paths covering the arcs.
Reduce excess flow along source-to-terminal paths, traversing an edge
forward to remove surplus and backward to add flow. When no such path
remains, the reachable set contains the source and excludes the terminal.
No original edge enters it and every leaving edge carries one unit.
Each complete test can cross this cut only once. The number of leaving
edges therefore certifies the minimum. The archive stores this cut and
the actual complete tests. No optimizer is needed for verification.

## Physical execution and controls

For each table, one image per plan was selected in cyclic order from
the same ten-image list. The launcher requested the next mask only
after emitting the current kernel. All 1,764 runs matched the offline
kernel IDs and produced equal finite output tensors on a Xeon 6973P-C.
This is in addition to the earlier one-word-per-message trial, which
tested ten images per word. A fresh run can be made with the
[workflow](../../../../../../.github/workflows/layout-suite.yml) at
`2f8c9c6d`. The two sets of executions use different sampling rules.

Run `python -B -S scripts/layout_suite_records.py reports/statistics/2026-12-28-layout-dispatch/advice/suites`
at the experiment repository root or use check 21 of the layout archive.
The check reconstructs the table and tests the paths, kernel identifiers,
costs and cuts. It reads recorded tensor comparisons without running the
networks again. For a uniform random control, count accepted prefixes and
suffixes at each end of an arc. Their product divided by the word count
is the probability p of visiting the entry in one test. For T independent
draws with replacement the expected number of covered entries is the sum
of 1 − (1 − p)^T over all valid entries.
