# Matrix · application · Parallel PBQP search

[Matrix execution, accumulation and reduction order](../matrix.md) · [Reading order](../../README.md#reading-order) · [Day links](../../../catalogue/README.md)

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-27-pbqp-applications](../../../statistics/2026-12-27-pbqp-applications/README.md) | XNNPACK tile timing reverses by shape. Optimized layouts track a constant plan on two decoders. | reviewed |
| P1 | application | [2026-12-27-pbqp-registers](../../../statistics/2026-12-27-pbqp-registers/README.md) | Exact witnesses for 20 rounds. Cross-clique moves hit 19 optima versus 17 natively. | reviewed |
| P1 | application | [2026-12-27-pbqp-codegen](../../../statistics/2026-12-27-pbqp-codegen/README.md) | Native solver changes have mixed effects. A schedule change removes nine hot spill and reload sites in a triggered case. | reviewed |
| P1 | application | [2026-12-27-pbqp-uniform](../../../statistics/2026-12-27-pbqp-uniform/README.md) | Volume matching beats uniform A6, but the unary plan gives lower measured error on all four checkpoints. | reviewed |
| P1 | application | [2026-12-27-pbqp-envelope](../../../statistics/2026-12-27-pbqp-envelope/README.md) | A second implementation excludes improvements at 7,280 volumes and finds eight injected errors. | reviewed |
| P1 | application | [2026-12-27-pbqp-profiles](../../../statistics/2026-12-27-pbqp-profiles/README.md) | Two levels reduce four-thread planning time by a factor of 65.14 on the largest graph. One small graph is slower. | reviewed |
| P1 | application | [2026-12-27-pbqp-deploy](../../../statistics/2026-12-27-pbqp-deploy/README.md) | A single FMA3 schedule change carries through 30 convolutions, approaching hand assembly on a streamed panel path. | reviewed |
| P1 | application | [2026-12-27-pbqp-replacements](../../../statistics/2026-12-27-pbqp-replacements/README.md) | All fitted winners are among the 33 measured probes. Model fitting adds no gain beyond the best trial. | reviewed |
| P1 | application | [2026-12-27-pbqp-prune](../../../statistics/2026-12-27-pbqp-prune/README.md) | Nine coefficients reproduce all 36 entries. Joint search improves on Wanda but slightly trails restarted descent on the test split. | reviewed |
| P1 | application | [2026-12-27-pbqp-mask-flow](../../../statistics/2026-12-27-pbqp-mask-flow/README.md) | At 30 sparse convolutions TAESD3 favors pair search over 48 single-site starts. Compensation changes the ranking by metric. | reviewed |
| P1 | application | [2026-12-27-pbqp-joint](../../../statistics/2026-12-27-pbqp-joint/README.md) | Equal-size 2:4 W4 with propagated targets reduces clipped decoder MSE by 10.79% versus pruning then rescaling on 100 validation crops. | reviewed |
| P1 | application | [2026-12-27-pbqp-quartet](../../../statistics/2026-12-27-pbqp-quartet/README.md) | At equal bytes, mixed codes cut clipped MSE vs fitted W3 by 15.39% and 19.89% on 200 test images per decoder. | reviewed |
| P1 | application | [2026-12-27-pbqp-prefix](../../../statistics/2026-12-27-pbqp-prefix/README.md) | On 30 matched layer jobs search gains 2.69× over enumeration at four threads and 2.43× from parallelism alone. Calibration arithmetic affects hashes. | reviewed |
| P1 | application | [2026-12-27-pbqp-coupling](../../../statistics/2026-12-27-pbqp-coupling/README.md) | Most gains persist with the initial family frozen. One sweep can improve layer objectives yet destabilize TAEF1. | reviewed |
| P1 | application | [2026-12-27-pbqp-single](../../../statistics/2026-12-27-pbqp-single/README.md) | At the middle TAESANA three-width budget, 12.51 ms becomes 8.52 ms. Screened CP-SAT proves 20 of 24 optima within four seconds each. | reviewed |
| P1 | application | [2026-12-27-pbqp-packet](../../../statistics/2026-12-27-pbqp-packet/README.md) | TAESD3 and TAEF1 load from 524,108 bytes. Mixed codes lower source MSE by 24.8% and 23.2% versus equal-length fitted dense files. | reviewed |
| P1 | application | [2026-12-27-pbqp-target](../../../statistics/2026-12-27-pbqp-target/README.md) | Shortcut correction alone has mixed effects. Optimizing the existing bias lowered mean source error for both decoders at unchanged storage. | reviewed |
| P1 | application | [2026-12-27-pbqp-native-size](../../../statistics/2026-12-27-pbqp-native-size/README.md) | At native Kodak resolution the original mixed format won versus both uniform controls. One centered TAEF1 outlier reversed the mean against the centered two-slot format. | reviewed |
| P1 | application | [2026-12-27-pbqp-grid](../../../statistics/2026-12-27-pbqp-grid/README.md) | Exact INT8 expansion on 2,112 rows per decoder. Lower one-thread latency requires more resident weight memory. | reviewed |
| P1 | application | [2026-12-27-pbqp-feedback](../../../statistics/2026-12-27-pbqp-feedback/README.md) | Eliminating a continuous suffix reduced deviation from FP32 against six discrete sweeps. A sparse alternative won on TAESD3 source error. | reviewed |
| P1 | application | [2026-12-27-pbqp-tree](../../../statistics/2026-12-27-pbqp-tree/README.md) | Identical decisions across 608,256 groups. Four workers achieved 3.62–4.23× versus conditional search. | reviewed |
| P1 | application | [2026-12-27-pbqp-generated](../../../statistics/2026-12-27-pbqp-generated/README.md) | Mixed group feedback lowered image error by 41.2% and 14.8% against equal-length dense and two-slot feedback on 64 generated outputs. | reviewed |
| P1 | application | [2026-12-27-pbqp-runtime](../../../statistics/2026-12-27-pbqp-runtime/README.md) | Wide byte dot products beat FP32 on two hosts. Prepacked oneDNN wins on latency and output fidelity at higher filter storage. | reviewed |
