# Do the frozen schedules still meet their deadlines?

[Protecting every finish time of a static race](protection.md)

[Schedule construction](../races/cutoffs/README.md) · [Fallback](../races/fallback/README.md) · [Full counts](latent.json) · [Input capture](../../../../scripts/pbqp_latent_orders.py) · [Replay](../../../../scripts/pbqp_schedule_transfer.py)

## Result

The static subsets selected on the photo graphs missed fewer deadlines
on this capture than any of the three schedules fitted for full coverage.
This reverses the five-worker comparison on the original graphs. The
five-worker schedule still has a smaller *worst* ratio on the new capture.
No one of these criteria implies the other. We do not retune on this test.

| Workers | Rule | Photo misses / 4,224 | New misses / 2,112 | Total new rounds | Worst new ratio | Index |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Volume | 165 | 92 | 15,386,165 | 23798/1565 | 2093 |
| 5 | Pause and resume | 0 | 32 | 14,590,867 | 400909/94571 | 2035 |
| 5 | Static | 8 | 9 | 13,315,805 | 8153/1565 | 2093 |
| 5 | Cyclic | — | 92 | 15,357,094 | 8 | 2093 |
| 6 | Restart | 0 | 15 | 13,864,408 | 400909/94571 | 2035 |
| 6 | Static | 3 | 7 | 13,253,592 | 5837/1565 | 2093 |
| 6 | Cyclic | — | 92 | 15,337,220 | 32/5 | 2093 |
| 8 | Fallback | 0 | 42 | 14,507,242 | 5901/1565 | 2093 |
| 8 | Static | 0 | 6 | 13,180,980 | 5837/1565 | 2093 |
| 8 | Cyclic | — | 92 | 15,299,188 | 1431/313 | 2093 |
| 8 | Plain cycle | — | 2,112 | 65,834,790 | 4 | 0 |

An em dash means not scored. The static backup sets were (0, 14, 17, 20),
(0, 6, 14, 17, 20) and (0, 3, 5, 6, 14, 17, 20), respectively.
The denominator uses only the fixed orders. Their best per-graph counts
sum to 16,459,468. Volume is computed separately and can beat that
reference. Rounds count simultaneous expansions, not elapsed time or
total work. The eight-worker fallback retains a guarantee for arbitrary
counts that static subsets lack. The plain cycle retains a factor of
four but misses the twofold deadline everywhere.

[First frozen replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52246035239)

## Changed input

Freeze the schedules at [39aa65d8](https://github.com/Vokerlee/tensor-inference-experiments/commit/39aa65d8def8aa591e09e59a1b10165af70b5dec).
Use TAEF1 only, since these generated codes are for the FLUX decoder.
Replace the eight encoded photos with the central 16 by 16 crops from
the first eight published FLUX.1-schnell latents. This is the same
[calibration protocol](../../../../scripts/pbqp_domain_transfer.py)
as the earlier domain comparison. The inputs have been used in decoder
experiments before. They were not used to fit these schedules.
Compare against all 32 fixed orders on every output channel in the
33 convolutions. Report within this one capture. A different host
may also change prices and counts.

## Controls

Use one worker continuously for volume except in the plain cycle.
The static control selects the other orders together on the original
4,224 graphs by the fewest missed deadlines, breaking ties by the
lexicographically first increasing index list. Each selected order runs
on its own worker. The cyclic control walks orders 0 through 31 with
wraparound, one expansion per worker per round. It keeps all 32 backups
live. Static and cyclic controls match worker counts, not peak memory.
In the fitted schedules, after the last backup interval only volume
continues, except in the eight-worker fallback that cycles forever.

## Reproduction

Run `python3 -B scripts/pbqp_schedule_transfer.py reports/statistics/2026-12-28-pbqp-geometry/latent/latent.json` from the repository root.
This uses the standard library and does not download inputs.
Each graph's reference is the minimum fixed count on that graph.
Misses exceed twice this minimum. The last column is the first zero-based
graph attaining the worst ratio in layer-major, channel-minor order.

[Hosted capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52245650370) · [Workflow](../../../../.github/workflows/pbqp-latent-orders.yml) · [Compiler](compiler.txt) · [Processor](cpu.txt) · [Packages](environment.txt)
