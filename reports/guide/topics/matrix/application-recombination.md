# Matrix · application · PBQP proposal recombination and validation

[Matrix execution, accumulation and reduction order](../matrix.md) · [Reading order](../../README.md#reading-order) · [Day links](../../../catalogue/README.md)

[Decoder formats and precision choices](application-decoder-files.md) · [Application map](../../../statistics/2026-12-27-pbqp-applications/README.md)

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-27-pbqp-rotations](../../../statistics/2026-12-27-pbqp-rotations/README.md) | Recombining nine quantized proposals reduces TAEF1 photo error by 4.38% against the original order at identical bytes. TAESD3 does not improve on that metric. | reviewed |
| P1 | application | [2026-12-27-pbqp-squares](../../../statistics/2026-12-27-pbqp-squares/README.md) | Integer remainders preserve all 4,224 solutions despite rounded guides. On one traversal per file, search took 3.31 and 2.77 seconds including guide construction. | reviewed |
| P1 | application | [2026-12-27-pbqp-confirmation](../../../statistics/2026-12-27-pbqp-confirmation/README.md) | On 250 disjoint inputs joint switches lowered MSE by 4.97% against a fixed magnitude budget and 2.77% against independent switches. Exact upgrades tied greedy within sampling uncertainty. | reviewed |
| P1 | application | [2026-12-27-pbqp-stability](../../../statistics/2026-12-27-pbqp-stability/README.md) | On 8 distinct calibration sets joint selection beat uniform codes on every fit. It improved all 264 local losses on the descent trajectory but won on final images in only 1 of 8 fits. | reviewed |
| P1 | application | [2026-12-27-pbqp-guides](../../../statistics/2026-12-27-pbqp-guides/README.md) | All four corrected guides recover the same 66 sampled assignments. A coarse uncorrected factor gave 25 strict losses. Ten changes on full-resolution factors were ties. | reviewed |
| P1 | application | [2026-12-27-pbqp-repeated](../../../statistics/2026-12-27-pbqp-repeated/README.md) | Five paired rounds on TAESD3 and TAEF1. Residual fitting took 33–34 s instead of 73–77 s for the stronger table-only control with identical files. | reviewed |
| P1 | application | [2026-12-27-pbqp-third](../../../statistics/2026-12-27-pbqp-third/README.md) | Third complete FLUX shard. A 524,108-byte TAEF1 file gave 6.37% lower MSE for 250 inputs. Wider INT4 per position remained better. | reviewed |
| P1 | application | [2026-12-27-pbqp-reader](../../../statistics/2026-12-27-pbqp-reader/README.md) | All eight fresh native reader processes matched the checked RGB bytes on one fixture. The architecture and execution libraries are still required. | reviewed |
| P1 | application | [2026-12-27-pbqp-census](../../../statistics/2026-12-27-pbqp-census/README.md) | All 264 archived optima verified across 226 distinct tables. Of those, 30 admitted a strict improvement over nine-start descent. | reviewed |
| P1 | application | [2026-12-27-pbqp-challengers](../../../statistics/2026-12-27-pbqp-challengers/README.md) | Pair descent closed part of the gap. A TAEF1 fit still gained 3.65% from exact selection. Another eight calibrations showed variability. | reviewed |
| P1 | application | [2026-12-27-pbqp-distance](../../../statistics/2026-12-27-pbqp-distance/README.md) | Nine failures among 226 distinct tables required at least three to eight simultaneous changes to improve on the returned vector. | reviewed |
| P1 | application | [2026-12-27-pbqp-parallel](../../../statistics/2026-12-27-pbqp-parallel/README.md) | Concurrent orders beat row workers for both complete writers and preserved the 24 file hashes on each host. | reviewed |
| P1 | application | [2026-12-27-pbqp-domain](../../../statistics/2026-12-27-pbqp-domain/README.md) | On 250 disjoint FLUX records the exact file had 5.50% and 1.70% higher MSE than pairwise descent under photo and generator calibration. | reviewed |
| P1 | application | [2026-12-27-pbqp-reductions](../../../statistics/2026-12-27-pbqp-reductions/README.md) | On variable domains elimination helps the split control. Residual fitting is still 3.34–3.98× faster for identical files on these two hosts. | reviewed |
| P1 | application | [2026-12-27-pbqp-choice](../../../statistics/2026-12-27-pbqp-choice/README.md) | Eight FP32 comparisons picked the best file in six of eight overlapping cases. The six-file rule still has a 14.06% worst-window penalty. | reviewed |
| P1 | application | [2026-12-27-pbqp-prospective](../../../statistics/2026-12-27-pbqp-prospective/README.md) | On 120 new images the chosen file beat photo-calibrated pairs by 5.55%. The same file won without exact candidates. Its MSE was 2.81% above the best tested file. | reviewed |
| P1 | application | [2026-12-27-pbqp-backend](../../../statistics/2026-12-27-pbqp-backend/README.md) | Replaying the same six files across two samples retains their within-fit order. Changing oneDNN availability at fit time reverses single and pair descent. | reviewed |
