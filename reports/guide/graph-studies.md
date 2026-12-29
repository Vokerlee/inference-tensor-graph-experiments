# Recover the two graph studies

For a single result, start with the [solver guide](../../docs/pbqp-paper.md)
or the [kernel selection example](../../docs/layout-apply.md).
For the full history use the six groups below. Directory names describe
the original experiments. The dispatch paper reuses the early axis and
mobile captures, even though their paths start with `pbqp-`.

## Three levels of reproduction

1. **Check a paper offline.** Use its [verification archive](../../docs/verification-archives.md).
   It checks the stored rows and mathematical claims. It does not time the model.
2. **Preserve the complete study records.** The immutable
   [experiment revision](https://github.com/Vokerlee/tensor-inference-experiments/tree/e9eba2d583ccaa82d45fa530940be881c5edb778)
   supplies 66 dated directories, including all 1,238 tracked files in them,
   scripts, requirements and 209 workflow definitions. The recovery tool
   and this index travel with them. Use a full clone with that commit available.
   No job logs, temporary Actions artifacts or current working-tree measurements
   are used. From the repository root, with CPython 3.12 and assertions enabled, run

   ```sh
   python3 -I -S scripts/restore_graph_studies.py --pack studies.zip
   python3 -m zipfile -e studies.zip restored
   cd restored
   python3 -I -S scripts/restore_graph_studies.py --verify
   python3 -I -S scripts/restore_graph_studies.py --replay
   ```

   Use a new destination. Keep the printed ZIP digest separately. The manifest
   detects changed or missing files but cannot authenticate an untrusted ZIP.
   Replay writes both checked archives to a new `rebuilt/` without Git, pip,
   a model cache or a GPU. The articles themselves are versioned separately.
3. **Repeat a physical measurement.** Read the environment and commands in
   the original record and the matching workflow at the pinned revision.
   Obtain the specified external inputs again. Weights, full corpora, temporary
   compiler builds and every intermediate tensor are outside this snapshot.
   The historical device pilot also needs the engine at the gitlink recorded
   in `study-manifest.json`. Use a full checkout for external links and
   submodules. Some pilots retain summaries only. Never infer individual
   samples from aggregates or treat new host timings as a checksum.

The historical snapshot above stays fixed. The subsequent
[dispatch stability check and repeat capture](../statistics/2026-12-28-layout-dispatch/labeled/policies/README.md#stability-of-the-price-comparison-and-repeated-execution)
are included in the layout verification kit at the later experiment
revision cited by the dispatch article. Run check 63 there.

## Which records support a decision?

| Decision | Inspect | Repeat with external inputs |
|---|---|---|
| Parallel export at equal quality of fit | [Paired records](../statistics/2026-12-28-pbqp-export/README.md#two-controlled-comparisons) and [proofs](../statistics/2026-12-28-pbqp-geometry/races/README.md) | [Same-host comparison](../../.github/workflows/pbqp-same-host.yml) and [vertex order](../../.github/workflows/pbqp-volume.yml). Check graph, assignment and file identity before timing. |
| Pay for an exact solution | [Price of proof](../statistics/2026-12-28-pbqp-export/premium/README.md) | [Pair descent comparison](../../.github/workflows/pbqp-premium.yml). Keep the image test distinct from the fitting objective. |
| Enforce a price ceiling | [Policy compilation](../statistics/2026-12-28-layout-dispatch/recovery/prices.md) and [live policies](../statistics/2026-12-28-layout-dispatch/labeled/policies/README.md) | [Feedback](../../.github/workflows/layout-feedback-inference.yml) and [protected block](../../.github/workflows/layout-deploy-validation.yml). Freeze the restriction before switching splits. |
| Check whether synthesis pays | [Independent choices](../statistics/2026-12-28-layout-dispatch/labeled/policies/README.md) | [Simple rules](../../.github/workflows/layout-hand-images.yml), [paid tests](../../.github/workflows/layout-query-images.yml) and [setup](../../.github/workflows/layout-onboard.yml). Keep preprocessing and setup separate. |

## All study roots

Each report appears once below. Nested records inherit the parent question.
The scripts, workflow names and numbers of files are not counts of independent trials.

### Kernel dispatch

The mobile and axis pilots precede the binding-request bound. Use the dispatch record for feedback, labeled data and negative controls.

[mobile](../statistics/2026-12-27-pbqp-mobile/README.md) ·
[axis](../statistics/2026-12-27-pbqp-axis/README.md) ·
[layout-lookahead](../statistics/2026-12-28-layout-lookahead/README.md) ·
[layout-dispatch](../statistics/2026-12-28-layout-dispatch/README.md)

### Exact export and search order

Compare identical graph costs and files before comparing time. Start with export for measured worker schedules and geometry for bounds and order selection.

[export](../statistics/2026-12-28-pbqp-export/README.md) ·
[geometry](../statistics/2026-12-28-pbqp-geometry/README.md) ·
[reductions](../statistics/2026-12-27-pbqp-reductions/README.md) ·
[repeated](../statistics/2026-12-27-pbqp-repeated/README.md) ·
[parallel](../statistics/2026-12-27-pbqp-parallel/README.md) ·
[batching](../statistics/2026-12-27-pbqp-batching/README.md) ·
[moments](../statistics/2026-12-27-pbqp-moments/README.md) ·
[direct](../statistics/2026-12-27-pbqp-direct/README.md) ·
[prefix](../statistics/2026-12-27-pbqp-prefix/README.md)

### Graph and solver controls

Follow the reduction, alternative solver and scheduling controls. These include unsuccessful orders and device-launch tests.

[applications](../statistics/2026-12-27-pbqp-applications/README.md) ·
[census](../statistics/2026-12-27-pbqp-census/README.md) ·
[dispatch](../statistics/2026-12-27-pbqp-dispatch/README.md) ·
[envelope](../statistics/2026-12-27-pbqp-envelope/README.md) ·
[frontier](../statistics/2026-12-27-pbqp-frontier/README.md) ·
[guides](../statistics/2026-12-27-pbqp-guides/README.md) ·
[profiles](../statistics/2026-12-27-pbqp-profiles/README.md) ·
[sat](../statistics/2026-12-27-pbqp-sat/README.md) ·
[squares](../statistics/2026-12-27-pbqp-squares/README.md) ·
[tree](../statistics/2026-12-27-pbqp-tree/README.md) ·
[domains](../statistics/2026-12-27-pbqp-domains/README.md) ·
[groups](../statistics/2026-12-27-pbqp-groups/README.md) ·
[stages](../statistics/2026-12-27-pbqp-stages/README.md) ·
[single](../statistics/2026-12-27-pbqp-single/README.md)

### Rounding and sparsity

Follow the development of candidate labels and local alternatives. Better fitted error need not improve the final image.

[alphabet](../statistics/2026-12-27-pbqp-alphabet/README.md) ·
[channels](../statistics/2026-12-27-pbqp-channels/README.md) ·
[challengers](../statistics/2026-12-27-pbqp-challengers/README.md) ·
[components](../statistics/2026-12-27-pbqp-components/README.md) ·
[coupling](../statistics/2026-12-27-pbqp-coupling/README.md) ·
[distance](../statistics/2026-12-27-pbqp-distance/README.md) ·
[escape](../statistics/2026-12-27-pbqp-escape/README.md) ·
[feedback](../statistics/2026-12-27-pbqp-feedback/README.md) ·
[grid](../statistics/2026-12-27-pbqp-grid/README.md) ·
[joint](../statistics/2026-12-27-pbqp-joint/README.md) ·
[mask-flow](../statistics/2026-12-27-pbqp-mask-flow/README.md) ·
[order](../statistics/2026-12-27-pbqp-order/README.md) ·
[prune](../statistics/2026-12-27-pbqp-prune/README.md) ·
[quartet](../statistics/2026-12-27-pbqp-quartet/README.md) ·
[replacements](../statistics/2026-12-27-pbqp-replacements/README.md) ·
[rotations](../statistics/2026-12-27-pbqp-rotations/README.md) ·
[taps](../statistics/2026-12-27-pbqp-taps/README.md) ·
[target](../statistics/2026-12-27-pbqp-target/README.md) ·
[uniform](../statistics/2026-12-27-pbqp-uniform/README.md)

### Deployment and data shifts

Read the held-out and changed-domain comparisons together. Track refits and reused inputs before pooling results.

[anchor](../statistics/2026-12-27-pbqp-anchor/README.md) ·
[backend](../statistics/2026-12-27-pbqp-backend/README.md) ·
[choice](../statistics/2026-12-27-pbqp-choice/README.md) ·
[confirmation](../statistics/2026-12-27-pbqp-confirmation/README.md) ·
[decoder](../statistics/2026-12-27-pbqp-decoder/README.md) ·
[domain](../statistics/2026-12-27-pbqp-domain/README.md) ·
[generated](../statistics/2026-12-27-pbqp-generated/README.md) ·
[kodak](../statistics/2026-12-27-pbqp-kodak/README.md) ·
[metadata](../statistics/2026-12-27-pbqp-metadata/README.md) ·
[native-size](../statistics/2026-12-27-pbqp-native-size/README.md) ·
[packet](../statistics/2026-12-27-pbqp-packet/README.md) ·
[portability](../statistics/2026-12-27-pbqp-portability/README.md) ·
[prospective](../statistics/2026-12-27-pbqp-prospective/README.md) ·
[reader](../statistics/2026-12-27-pbqp-reader/README.md) ·
[runtime](../statistics/2026-12-27-pbqp-runtime/README.md) ·
[stability](../statistics/2026-12-27-pbqp-stability/README.md) ·
[third](../statistics/2026-12-27-pbqp-third/README.md)

### Historical compiler controls

Keep these as context for the original application. They supply no evidence for the neural-network timings.

[codegen](../statistics/2026-12-27-pbqp-codegen/README.md) ·
[deploy](../statistics/2026-12-27-pbqp-deploy/README.md) ·
[registers](../statistics/2026-12-27-pbqp-registers/README.md)
