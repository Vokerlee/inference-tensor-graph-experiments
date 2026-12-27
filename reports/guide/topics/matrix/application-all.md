# Matrix · application · Matrix execution, accumulation and reduction order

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
| P2 | application | [2026-12-20-ltx-skip-prefix-interval](../../../statistics/2026-12-20-ltx-skip-prefix-interval/README.md) | Does an already available GEMM prefix certify a narrower LTX skip? | comparison |
| P2 | application | [2026-12-20-sana-early-projection-omission](../../../statistics/2026-12-20-sana-early-projection-omission/README.md) | Early modulation and whole-panel projection omission in SANA | comparison |
| P2 | application | [2026-12-20-sana-projection-bias](../../../statistics/2026-12-20-sana-projection-bias/README.md) | A dynamic attention center as output projection bias | comparison |
| P3 | application | [2026-12-02-ltx-complete-request-work](../../../statistics/2026-12-02-ltx-complete-request-work/README.md) | Complete LTX request work and matrix interfaces | title |
| P3 | application | [2026-12-02-sana-discovery-sfc4-hermitian46-regions](../../../statistics/2026-12-02-sana-discovery-sfc4-hermitian46-regions/README.md) | SANA discovery: Hermitian46-product SFC control | title |
| P3 | application | [2026-12-02-sana-followup-sfc4-hermitian46-regions](../../../statistics/2026-12-02-sana-followup-sfc4-hermitian46-regions/README.md) | SANA followup: Hermitian46-product SFC control | title |
| P3 | application | [2026-12-07-ltx-d4d-step-quality](../../../statistics/2026-12-07-ltx-d4d-step-quality/README.md) | Fixed mean–delta projection controls on a complete native LTX step | title |
| P3 | application | [2026-12-08-sana-decoded-quality.md](../../../2026-12-08-sana-decoded-quality.md) | SANA projection controls through the native image decoder | title |
| P3 | application | [2026-12-17-coordinate-repair-transfer](../../../statistics/2026-12-17-coordinate-repair-transfer/README.md) | Transfer to fixed-W8 GEMM and Wan temporal contrasts | title |
| P3 | application | [2026-12-17-learned-wan-rhs-scales](../../../statistics/2026-12-17-learned-wan-rhs-scales/README.md) | Joint scale recoding on learned Wan weight panels | title |
| P3 | application | [2026-12-17-ltx-fast-matrix](../../../statistics/2026-12-17-ltx-fast-matrix/README.md) | Implicit im2col and Winograd with faster matrix service | title |
| P3 | application | [2026-12-17-ltx-lhs-fifo](../../../statistics/2026-12-17-ltx-lhs-fifo/README.md) | Finite operand-link credit under faster matrix service | title |
| P3 | application | [2026-12-17-ltx-partial-tile](../../../statistics/2026-12-17-ltx-partial-tile/README.md) | Partial learned LTX receivers with cold or resident RHS weights | title |
| P3 | application | [2026-12-18-grn-joint-projection-state](../../../statistics/2026-12-18-grn-joint-projection-state/README.md) | Retained projection state at the ConvNeXt GRN join | title |
| P3 | application | [2026-12-18-grn-selective-envelope](../../../statistics/2026-12-18-grn-selective-envelope/README.md) | Selective projection envelope at the GRN barrier | title |
| P3 | application | [2026-12-18-wan-segmented-accumulation](../../../statistics/2026-12-18-wan-segmented-accumulation/README.md) | Local accumulation of scaled partials on learned Wan weight panels | title |
