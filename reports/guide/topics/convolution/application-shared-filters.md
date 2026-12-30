# Convolution · application · Shared filters and response tests

[Convolution, im2col and Winograd](../convolution.md) · [Reading order](../../README.md#reading-order) · [Day links](../../../catalogue/README.md)

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-30-dilation-return-store](../../../statistics/2026-12-30-dilation-return-store/README.md) | Two free-order vectors or 438 raster vectors support full sharing on 72 by 72. One free-order vector recovers all but 72 issues. | reviewed |
| P1 | application | [2026-12-30-shared-dilation](../../../statistics/2026-12-30-shared-dilation/README.md) | Whole-layer centre pairing beats the complete-grid guarantee. A shifted matching covers 2,522 pairs at 65 by 65, but a separate gain changes 165 bytes. | reviewed |
| P1 | application | [2026-12-31-banked-inverse](../../../statistics/2026-12-31-banked-inverse/README.md) | Reordering uses two bank accesses to cut result writes from 32 to 20 MiB. Gated private and result traffic together rises from 144 to 152 MiB. | reviewed |
| P1 | application | [2026-12-31-interval-return](../../../statistics/2026-12-31-interval-return/README.md) | Moving a partial inverse ahead of a 256-byte link preserves the exact layer output with 64 KiB of scratch. Full inversion trades twice the private state for half as many result writes. | reviewed |
| P1 | application | [2026-12-30-square-service](../../../statistics/2026-12-30-square-service/README.md) | The shifted square takes 134715 ticks. At 384 bytes per tick the write path alone exceeds the old strip time. | reviewed |
| P1 | application | [2026-12-30-square-return](../../../statistics/2026-12-30-square-return/README.md) | All ten four-bit banks permit the same 15-bit shift at activation peak six. No signed split covers fifteen. | reviewed |
| P1 | application | [2026-12-30-grouped-banks](../../../statistics/2026-12-30-grouped-banks/README.md) | Every contiguous 14-channel group and all ten nine-bank stacks give full column rank on the frozen integer filters. | reviewed |
| P1 | application | [2026-12-30-tolerant-rank](../../../statistics/2026-12-30-tolerant-rank/README.md) | With one code of slack all ten banks still require full tap rank in some channel of any stationary replacement. | reviewed |
| P1 | application | [2026-12-27-tied-receiver](../../../statistics/2026-12-27-tied-receiver/README.md) | Three rounding ties force identical affine rows at a fixed nonlinear receiver. One-code tolerance breaks this result. | reviewed |
| P1 | application | [2026-12-27-dense-operands](../../../statistics/2026-12-27-dense-operands/README.md) | Even trained-weight specialization lacks independent directions for a cheaper minimal dense transform. | reviewed |
