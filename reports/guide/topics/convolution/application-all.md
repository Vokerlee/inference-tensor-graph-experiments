# Convolution · application · Convolution, im2col and Winograd

[Convolution, im2col and Winograd](../convolution.md) · [Reading order](../../README.md#reading-order) · [Day links](../../../catalogue/README.md)

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-30-swin2sr-broadcast](../../../statistics/2026-12-30-swin2sr-broadcast/README.md) | The trained upsampler requires at least 536 slots per complete pair. The bound does not exclude arbitrary reader rates. | reviewed |
| P1 | application | [2026-12-30-weight-arrivals](../../../statistics/2026-12-30-weight-arrivals/README.md) | Vertical dispatch ties on the original input. Raw retention plus two banks, forwarding or independent halves crosses the stronger worst-case deadline. | reviewed |
| P1 | application | [2026-12-30-grouped-banks](../../../statistics/2026-12-30-grouped-banks/README.md) | Every contiguous 14-channel group and all ten nine-bank stacks give full column rank on the frozen integer filters. | reviewed |
| P1 | application | [2026-12-30-tolerant-rank](../../../statistics/2026-12-30-tolerant-rank/README.md) | With one code of slack all ten banks still require full tap rank in some channel of any stationary replacement. | reviewed |
| P1 | application | [2026-12-27-tied-receiver](../../../statistics/2026-12-27-tied-receiver/README.md) | Three rounding ties force identical affine rows at a fixed nonlinear receiver. One-code tolerance breaks this result. | reviewed |
| P1 | application | [2026-12-27-dense-operands](../../../statistics/2026-12-27-dense-operands/README.md) | Even trained-weight specialization lacks independent directions for a cheaper minimal dense transform. | reviewed |
| P1 | application | [2026-12-27-paired-spatial](../../../statistics/2026-12-27-paired-spatial/README.md) | A fixed signed row removes carry state on five filter banks. The eight-tick path requires independent ports. | reviewed |
| P1 | application | [2026-12-27-winograd-carry](../../../statistics/2026-12-27-winograd-carry/README.md) | Four shared bits recover the trained integer response. Odd reduction ties and direct convolution can select better precision. | reviewed |
| P1 | application | [2026-12-24-folded-volume](../../../statistics/2026-12-24-folded-volume/README.md) | On 32 retained tiles 1810 of 2048 positions fit one issue. Two temporary banks sustain even the all-short stream. | reviewed |
| P1 | application | [2026-12-24-ltx-static-return](../../../statistics/2026-12-24-ltx-static-return/README.md) | The norm-only compiler control excludes dynamic high-digit protection on the 1024-output LTX upsampler. | reviewed |
| P1 | application | [2026-12-04-winograd-reduction-and-output-cost.md](../../../2026-12-04-winograd-reduction-and-output-cost.md) | Changing reduction width changes the useful transform axes. Include partial sums and inverse transforms. | reviewed |
| P2 | application | [2026-12-20-wan-launch-liveness](../../../statistics/2026-12-20-wan-launch-liveness/README.md) | A retained-value separator explains the Winograd capacity gap | comparison |
| P2 | application | [2026-12-20-wan-subframe-addresses](../../../statistics/2026-12-20-wan-subframe-addresses/README.md) | Last-reader address reuse in direct and Winograd convolution | comparison |
| P2 | application | [2026-12-21-wan-write-coalescing](../../../statistics/2026-12-21-wan-write-coalescing/README.md) | Combining writes instead of assembling reads in a Wan convolution feeder | comparison |
| P3 | application | [2026-12-01-sana-exact-factor](../../../statistics/2026-12-01-sana-exact-factor/README.md) | Exact factor-normalized A8 Winograd: complete SANA pilot | title |
| P3 | application | [2026-12-02-ltx-encoded-convolution-controls](../../../statistics/2026-12-02-ltx-encoded-convolution-controls/README.md) | Sampled encoded LTX convolution controls | title |
| P3 | application | [2026-12-02-ltx-native-convolution-captures](../../../statistics/2026-12-02-ltx-native-convolution-captures/README.md) | Native LTX convolution captures | title |
| P3 | application | [2026-12-02-sana-discovery-common-winograd-observer](../../../statistics/2026-12-02-sana-discovery-common-winograd-observer/README.md) | SANA discovery: common-output Winograd selection probes | title |
| P3 | application | [2026-12-02-sana-discovery-verified-winograd-families](../../../statistics/2026-12-02-sana-discovery-verified-winograd-families/README.md) | SANA discovery: published Winograd transform-family controls | title |
| P3 | application | [2026-12-02-sana-followup-common-winograd-observer](../../../statistics/2026-12-02-sana-followup-common-winograd-observer/README.md) | SANA followup: common-output Winograd selection probes | title |
| P3 | application | [2026-12-02-sana-followup-verified-winograd-families](../../../statistics/2026-12-02-sana-followup-verified-winograd-families/README.md) | SANA followup: published Winograd transform-family controls | title |
| P3 | application | [2026-12-17-ltx-fragment-transport](../../../statistics/2026-12-17-ltx-fragment-transport/README.md) | Weight prefetch and vector overlap for encoded convolution | title |
| P3 | application | [2026-12-17-ltx-source-state](../../../statistics/2026-12-17-ltx-source-state/README.md) | Shared retention of raw words and prepared convolution packets | title |
| P3 | application | [2026-12-17-wan-source-moments](../../../statistics/2026-12-17-wan-source-moments/README.md) | What equal source moments preserve across two hardware convolution paths | title |
| P3 | application | [2026-12-17-wan-source-staging](../../../statistics/2026-12-17-wan-source-staging/README.md) | Shared staging for active and prefetched convolution inputs | title |
| P3 | application | [2026-12-17-wan-source-transactions](../../../statistics/2026-12-17-wan-source-transactions/README.md) | Cold packed source transactions for two convolution lowerings | title |
| P3 | application | [2026-12-18-ltx-return-cut](../../../statistics/2026-12-18-ltx-return-cut/README.md) | Finite carrier placement in a banked LTX Winograd inverse | title |
| P3 | application | [2026-12-18-wan-joint-gram](../../../statistics/2026-12-18-wan-joint-gram/README.md) | An energy-matched convolution cell can still need a wide fallback | title |
| P3 | application | [2026-12-18-wan-joint-temporal-cells](../../../statistics/2026-12-18-wan-joint-temporal-cells/README.md) | One source with identical operand packets and incompatible convolution choices | title |
| P3 | application | [2026-12-18-wan-joint-temporal-moments](../../../statistics/2026-12-18-wan-joint-temporal-moments/README.md) | Joint convolution messages, exact source moments and their release times | title |
