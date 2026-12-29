# Offline checks for the two graph studies

For all development runs, controls and original workflow definitions,
use the [full study snapshot](../reports/guide/graph-studies.md).
The two smaller archives cover selected claims.

Each archive can be built separately. Check out the revision used in
the study. From the repository root, use Python 3.12 with assertions
enabled. No neural network weights, network access or GPU are needed
for the standard checks.

| Question | Build and test | First evidence after extraction |
|---|---|---|
| [How much parallel search is necessary?](pbqp-paper.md) | `python3 -B scripts/review_archives.py pbqp out` | `python verify.py 1` checks the three simultaneous minima. Check 11 proves the price of reducing storage. Open `docs/pbqp-portfolio.html` to change the order set. In `docs/pbqp-stopping.html`, retain an order and inspect the first proof for any graph. [Checks 13 and 14](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/minimax.md) compare exact worst ratios and replay the individual deadlines. [Check 15](../reports/statistics/2026-12-28-pbqp-geometry/races/beams/README.md) audits approximate search on a fresh fit. [Check 16](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/minimax.md#individual-and-joint-losses) verifies the exact decomposition of 578 delayed proofs without an optimizer. [Checks 17 and 18](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/service.md) compare periodic charges to changes of search state. [Check 19](../reports/statistics/2026-12-28-pbqp-export/consensus/README.md) audits a rule that requires proof only when local starts disagree. Check 20 replays fixed proof quotas. [Check 21](../reports/statistics/2026-12-28-pbqp-export/discovery/README.md) audits early costs and proof bounds. [Check 22](../reports/statistics/2026-12-28-pbqp-geometry/races/children/README.md) verifies the mandatory prefix counts. [Check 23](../reports/statistics/2026-12-28-pbqp-geometry/races/matched/README.md) audits races retaining the volume order. [Check 24](../scripts/pbqp_reference_check.py) separates image MSE from FP32 deviation. With NumPy 2.5.4 use `python -B scripts/pbqp_reference_check.py --bootstrap` to replay the eight paired intervals. [Checks 25 and 26](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/ownership/README.md) replay worker-local search schedules and measured suspension costs. |
| [Which precision flags must arrive early?](../reports/statistics/2026-12-28-layout-dispatch/advance/README.md) | `python3 -B scripts/review_archives.py layout out` | Open `docs/layout-flag.html` to choose a layout. Run `python verify.py` to audit the scheduled decisions. |
| [Three-request sender at 37 bits](../reports/statistics/2026-12-28-layout-dispatch/advice/source/clustered/README.md) | Use the same layout archive. | Checks 28–31 reconstruct both endpoints, test the 86 conflicts against systematic transmission and reprice the two lower bounds. [Check 32](../reports/statistics/2026-12-28-layout-dispatch/advice/source/calendar.md) verifies the minimum sender lookahead with five freely placed bytes. |
| [Future transition prices](../reports/statistics/2026-12-28-layout-dispatch/backlog/prices.md) | Use the same layout archive. | Check 33 compares release times with all tied paths to reachable exits and verifies local decisions under arbitrary downstream prices. [Check 34](../reports/statistics/2026-12-28-layout-dispatch/backlog/mixtures.md) verifies independent blockwise table changes and their minimum price horizons. [Check 35](../reports/statistics/2026-12-28-layout-dispatch/alphabets.md) certifies the four-mask policy with two future requests. [Checks 36 to 40](../reports/statistics/2026-12-28-layout-dispatch/immediate/README.md) certify the number of immediately selectable plans and audit 200 live executions. |
| [Minimum initial message](../reports/statistics/2026-12-28-layout-dispatch/advice/README.md) | Use the same layout archive. | Checks 10 to 13 verify message counts, deadlines, table bytes and recorded inference. Check 14 tests the cost of shorter messages. Checks 15 to 17 cover joint coding of requests and routes. Change any of the 36 flags in `docs/layout-stream.html` and inspect each packet. Check 18 verifies the family requiring the largest initial read. Checks 19 and 20 verify [five-byte dispatch](../reports/statistics/2026-12-28-layout-dispatch/advice/bytes.md) and the raw-flag obstruction. [Check 21](../reports/statistics/2026-12-28-layout-dispatch/advice/suites/README.md) verifies minimum complete dispatch suites. [Checks 22–27](../reports/statistics/2026-12-28-layout-dispatch/advice/source/README.md) verify sender lookahead and compare the processing costs at both ends. |

Unzip the selected `out/*-verification.zip` and follow its README.
The manifest records the checkout revision, individual file digests
and commands. Build from a clean checkout so the revision describes
the inputs. Digests detect accidental changes within an archive.
A trusted source revision is required to authenticate the contents.

The [optional solver replay](../scripts/pbqp_replay_sample.py) requires
GCC with OpenMP and NumPy as specified in the PBQP archive. It builds
the solver and solves 66 development graphs from public integer
tables. The independent graph controls use stored assignments.
The 4,224 inputs used to fit search schedules are represented by
their work counts. Recomputing those matrices from the original
decoders requires the separate [full experiment](pbqp-paper.md).
The layout archive recalculates kernel choices from prices and checks
the paired inference records. To repeat the physical network runs,
follow the [model procedure](../reports/statistics/2026-12-28-layout-dispatch/advance/execution/README.md).

[Build and verification workflow](../.github/workflows/review-archives.yml)
