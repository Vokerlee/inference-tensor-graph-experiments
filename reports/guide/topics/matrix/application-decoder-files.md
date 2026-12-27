# Matrix · application · PBQP decoder files and precision choices

[Matrix execution, accumulation and reduction order](../matrix.md) · [Reading order](../../README.md#reading-order) · [Day links](../../../catalogue/README.md)

[Solvers and compiler controls](application-pbqp.md)

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-27-pbqp-packet](../../../statistics/2026-12-27-pbqp-packet/README.md) | TAESD3 and TAEF1 load from 524,108 bytes. Mixed codes lower source MSE by 24.8% and 23.2% versus equal-length fitted dense files. | reviewed |
| P1 | application | [2026-12-27-pbqp-target](../../../statistics/2026-12-27-pbqp-target/README.md) | Shortcut correction alone has mixed effects. Optimizing the existing bias lowered mean source error for both decoders at unchanged storage. | reviewed |
| P1 | application | [2026-12-27-pbqp-native-size](../../../statistics/2026-12-27-pbqp-native-size/README.md) | At native Kodak resolution the original mixed format won versus both uniform controls. One centered TAEF1 outlier reversed the mean against the centered two-slot format. | reviewed |
| P1 | application | [2026-12-27-pbqp-grid](../../../statistics/2026-12-27-pbqp-grid/README.md) | Exact INT8 expansion on 2,112 rows per decoder. Lower one-thread latency requires more resident weight memory. | reviewed |
| P1 | application | [2026-12-27-pbqp-feedback](../../../statistics/2026-12-27-pbqp-feedback/README.md) | Eliminating a continuous suffix reduced deviation from FP32 against six discrete sweeps. A sparse alternative won on TAESD3 source error. | reviewed |
| P1 | application | [2026-12-27-pbqp-tree](../../../statistics/2026-12-27-pbqp-tree/README.md) | Identical decisions across 608,256 groups. Four workers achieved 3.62–4.23× versus conditional search. | reviewed |
| P1 | application | [2026-12-27-pbqp-generated](../../../statistics/2026-12-27-pbqp-generated/README.md) | Mixed group feedback lowered image error by 41.2% and 14.8% against equal-length dense and two-slot feedback on 64 generated outputs. | reviewed |
| P1 | application | [2026-12-27-pbqp-direct](../../../statistics/2026-12-27-pbqp-direct/README.md) | Whole export gained 1.018–1.027× versus enumeration. A new process reproduced all pixels without original weights. | reviewed |
| P1 | application | [2026-12-27-pbqp-moments](../../../statistics/2026-12-27-pbqp-moments/README.md) | Thirteen relative products plus corrected borders yielded identical files at 1.20–1.46× export speed. | reviewed |
| P1 | application | [2026-12-27-pbqp-alphabet](../../../statistics/2026-12-27-pbqp-alphabet/README.md) | Mixed reduced generated-image MSE by 9.90% against 3,750 two-slot labels. A magnitude budget matched it. | reviewed |
| P1 | application | [2026-12-27-pbqp-batching](../../../statistics/2026-12-27-pbqp-batching/README.md) | Across two decoder and CPU pairs, export accelerated 1.09–1.45× at four threads and identical file bytes. | reviewed |
| P1 | application | [2026-12-27-pbqp-taps](../../../statistics/2026-12-27-pbqp-taps/README.md) | On 96 unused generated outputs, joint switches reduced MSE 5.92% against the best fixed code and 2.42% against independent switches. | reviewed |
| P1 | application | [2026-12-27-pbqp-metadata](../../../statistics/2026-12-27-pbqp-metadata/README.md) | Joint allocation at the same file length cut published-image MSE 8.36% over unary ranking on 82 additional FLUX inputs. | reviewed |
| P1 | application | [2026-12-27-pbqp-portability](../../../statistics/2026-12-27-pbqp-portability/README.md) | Against per-channel INT4, joint switches reduced photo MSE by 4.09% and 5.12% at 18.41% fewer bytes. The FP32 comparison reversed on TAESD3. | reviewed |
| P1 | application | [2026-12-27-pbqp-order](../../../statistics/2026-12-27-pbqp-order/README.md) | The peak followed the last processing rank for all nine cyclic orders on both decoders. | reviewed |
| P1 | application | [2026-12-27-pbqp-components](../../../statistics/2026-12-27-pbqp-components/README.md) | Only 14 and 4 of 33 layers required the shared capacity recurrence. Independent checks agreed on all 66 objectives. | reviewed |
| P1 | application | [2026-12-27-pbqp-rotations](../../../statistics/2026-12-27-pbqp-rotations/README.md) | Recombining nine quantized proposals reduces TAEF1 photo error by 4.38% against the original order at identical bytes. TAESD3 does not improve on that metric. | reviewed |
| P1 | application | [2026-12-27-pbqp-squares](../../../statistics/2026-12-27-pbqp-squares/README.md) | Integer remainders preserve all 4,224 solutions despite rounded guides. On one traversal per file, search took 3.31 and 2.77 seconds including guide construction. | reviewed |
| P1 | application | [2026-12-27-pbqp-confirmation](../../../statistics/2026-12-27-pbqp-confirmation/README.md) | On 250 disjoint inputs joint switches lowered MSE by 4.97% against a fixed magnitude budget and 2.77% against independent switches. Exact upgrades tied greedy within sampling uncertainty. | reviewed |
| P1 | application | [2026-12-27-pbqp-stability](../../../statistics/2026-12-27-pbqp-stability/README.md) | On 8 distinct calibration sets joint selection beat uniform codes on every fit. It improved all 264 local losses on the descent trajectory but won on final images in only 1 of 8 fits. | reviewed |
| P1 | application | [2026-12-27-pbqp-guides](../../../statistics/2026-12-27-pbqp-guides/README.md) | All four corrected guides recover the same 66 sampled assignments. A coarse uncorrected factor gave 25 strict losses. Ten changes on full-resolution factors were ties. | reviewed |
| P1 | application | [2026-12-27-pbqp-repeated](../../../statistics/2026-12-27-pbqp-repeated/README.md) | Five paired rounds on TAESD3 and TAEF1. Residual fitting took 33–34 s instead of 73–77 s for the stronger table-only control with identical files. | reviewed |
| P1 | application | [2026-12-27-pbqp-runtime](../../../statistics/2026-12-27-pbqp-runtime/README.md) | Wide byte dot products beat FP32 on two hosts. Prepacked oneDNN wins on latency and output fidelity at higher filter storage. | reviewed |
