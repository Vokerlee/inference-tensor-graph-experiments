"""Build two small, offline bundles from the published experimental records."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


BASE = Path(__file__).resolve().parents[1]
DATA = "reports/statistics/2026-12-28-"
RACES = DATA + "pbqp-geometry/races"
EXPORT = DATA + "pbqp-export"
DISPATCH = DATA + "layout-dispatch"
REPLAY = DATA + "layout-lookahead/replay"


@dataclass(frozen=True)
class Kit:
    title: str
    scope: str
    checks: tuple
    files: tuple


PBQP = Kit(
    "Parallel PBQP Search with Squared Residuals",
    """Open docs/pbqp-witness.html, docs/pbqp-portfolio.html and docs/pbqp-stopping.html locally.
The last view lets you retain one order and inspect every first proof.
The checks reconstruct coverage, assign expansion slots and verify
capacity inequalities, including the eight-worker fallback. They also
recompute paired export statistics and check a family of search trees.
The count matrices and timing records are inputs. Replaying a schedule
does not measure wall time or rerun the calibration and export.

## Fit your own filter

Read docs/pbqp-fitting.md and run `python -B scripts/pbqp_fit.py`. The
example checks 19,683 choices and the reconstruction from patches.
Use the same dependencies as for the native search below.
For a four-channel input, run `python -B scripts/pbqp_layer_test.py` in
a fresh extraction. It compares 1 to 4 workers on the stored graphs and
writes layer.npz. Follow the layer commands in docs/pbqp-fitting.md to
produce and independently verify the integer tables and assignment.

## Repair an existing layer

To check a real layer with NumPy but no compiler, follow the two-line
example in docs/pbqp-fitting.md under “Keep admissible filters”.
The six required changes have witnesses. Use the same command on your
own input and report. Check 32 replays the full four-fit comparison
from the saved integer costs. Check 33 tests reusing a list after recalibration.

## Independent audit without a compiler

With Python 3.12 and NumPy 2.5.4 run `python -B scripts/pbqp_integer_check.py`.
This certifies the 66 stored optima using exact integer elimination instead
of the native search bound. See docs/pbqp-fitting.md to check your own
integer loss interval.

## Optional native search

In a Linux x86-64 environment with Python 3.12, GCC 13, OpenMP and
NumPy 2.5.4, run `python -B scripts/pbqp_replay_sample.py`. This compiles
the C++20 solver in a new temporary directory. It recomputes 66
development graphs, each in 32 fixed orders and two pairs of geometric orders,
and independently reprices 594 recorded assignments. All 30 output
fields for the three solutions must match. Differences in work counts
are listed separately because factorization can vary across platforms.
These 66 graphs are distinct from the 4,224 used for scheduling.
The scheduling checks use the larger recorded matrices directly.
Check 8 freezes the schedules and chooses static orders on these same
matrices before replaying another 2,112 generated-calibration graphs.
Check 9 adds two short schedules motivated by this comparison. Their
generated-input counts are retrospective, not a second validation set.
Check 10 constructs and verifies the sharp five- and six-worker bounds.
Check 11 proves the sharp cost of saving one live state with five workers
and eight rules. Check 12 uses the original expansion slots to measure
which proofs are delayed when the searches restart.
Check 13 verifies both exact worst ratios for four, five and six workers.
Check 14 replays the second five-worker schedule.
Check 15 audits the gaps and paired stage times on a separate fit.
Check 16 excludes a 443rd preserved deadline without an optimizer and
separates 526 individually forced delays from 52 additional losses.
It reconstructs five other schedules meeting the latter targets.
Check 17 verifies periodic batch deadlines at 14 sizes. Check 18 prices
search changes with fixed worker and state sequences.
Check 19 audits agreement of all nine local starts against exact search
on four separate fits. It replays the reported decisions and timing
statistics from the logs, without regenerating the convolution data.
Check 20 assigns a fixed quota of proofs to each layer and measures
how much of the remaining integer cost gap these calls could remove.
Check 21 verifies discovery times and the frontier bounds at five limits.
Check 22 verifies mandatory prefix counts. The native sample replay
recomputes the perfect child order and its matching threshold count.
Check 23 retains the volume order inside every measured race.
Check 24 verifies the RGB reference and distinguishes FP32 error. To
regenerate all eight paired intervals with NumPy 2.5.4 run
    python -B scripts/pbqp_reference_check.py --bootstrap

Check 25 replays all three worker-local timetables on 4,224 inputs.
Check 26 verifies all paired timing summaries and observed worker prefixes.
To enumerate the lower certificates for check 25 in the extracted folder:
    g++ -std=c++20 -O3 scripts/pbqp_owner_proof.cpp -o proof
    python -B scripts/pbqp_owner_proof.py
No integer optimizer is needed. The six-worker bounds differ.
Checks 27 and 28 compare stopping at saved checkpoints with pruning
against a relative loss target. Read the tolerance report for scope.
Check 29 tests arbitrary channel subsets and unknown channel weights.
Check 30 verifies compact guide reconstruction on complete exports.
Check 31 bounds the benefit of launching backup orders at first idleness.
See reports/statistics/2026-12-28-pbqp-export/compact/README.md.
""",
    (
        ("Joint minima", "pbqp_joint_check", f"{RACES}/cutoffs"),
        ("Dedicated orders", "pbqp_cover_check", f"{RACES}/coverage/covers.json"),
        ("Resumable orders", "pbqp_tape_check", f"{RACES}/schedules/tapes.json"),
        ("Unseen counts", "pbqp_frame_check", f"{RACES}/fallback/frames.json"),
        ("Complete export", "pbqp_export_check", EXPORT),
        ("Exact arithmetic", "pbqp_separation"),
        ("Equal spectra", "pbqp_cube"),
        ("Calibration transfer", "pbqp_schedule_transfer", DATA+"pbqp-geometry/latent/latent.json"),
        ("Protect static races", "pbqp_protected", DATA+"pbqp-geometry/latent/latent.json"),
        ("Slowdown frontier", "pbqp_protection_check", DATA+"pbqp-geometry/latent/protected/protection.json"),
        ("Recomputation cost", "pbqp_eviction_check", f"{RACES}/cutoffs/eviction.json",
         f"{RACES}/cutoffs/joint-lower.json"),
        ("First proof delay", "pbqp_stopping", f"{RACES}/cutoffs/stops.json"),
        ("Minimax ratios", "pbqp_minimax_check", f"{RACES}/schedules/minimax.json",
         f"{RACES}/schedules/ratios.json"),
        ("Static deadlines", "pbqp_preserve_check", f"{RACES}/schedules/preserve.json"),
        ("Coordinate beams", "pbqp_beam_check"),
        ("Individual deadlines", "pbqp_individual_check", f"{RACES}/schedules/individual.json"),
        ("Periodic charges", "pbqp_batched_service_check", f"{RACES}/schedules/frames.json",
         f"{RACES}/schedules/service.json"),
        ("Search changes", "pbqp_service_events_check", RACES, f"{RACES}/schedules/event.json"),
        ("Agreement of local starts", "pbqp_consensus_check"),
        ("Fixed proof quotas", "pbqp_proof_quota"),
        ("Discovery and proof", "pbqp_discovery_check"),
        ("Perfect child order", "pbqp_child_check"),
        ("Matched races", "pbqp_matched_check"),
        ("RGB and FP32 references", "pbqp_reference_check"),
        ("Worker-local schedules", "pbqp_owner_proof", "--replay"),
        ("Interrupted searches", "pbqp_continuation_check"),
        ("Certified layer gain", "pbqp_progress", f"{EXPORT}/tolerance/checkpoints.json"),
        ("Relative filter loss", "pbqp_tolerance_check"),
        ("Arbitrary channel groups", "pbqp_group_loss"),
        ("Compact worker reconstruction", "pbqp_compact_check"),
        ("Backups at first idleness", "pbqp_idle_backup", f"{RACES}/schedules/backup.json"),
        ("Minimum filter replacements", "pbqp_retain_check"),
        ("Repeating calibration across captures", "pbqp_refit_stability"),
    ),
    (
        f"{RACES}/schedules/switches.json", f"{RACES}/schedules/README.md",
        f"{RACES}/schedules/ownership/*.json", f"{RACES}/schedules/ownership/*/*.json",
        f"{RACES}/schedules/ownership/*/environment.txt",
        "scripts/pbqp_owner_proof.cpp", "scripts/pbqp_owner_check.py",
        "scripts/pbqp_continuation.cpp", "scripts/pbqp_continuation.py",
        "scripts/pbqp_native_race.py",
        *(f"reports/statistics/2026-12-27-pbqp-{shard}/{file}.json"
          for shard in ("third", "domain") for file in ("test", "primary", "inputs")),
        f"{RACES}/matched/*/matched.json", f"{RACES}/matched/README.md",
        f"{RACES}/children/work.json", "scripts/pbqp_child_orders.cpp", "scripts/pbqp_child_orders.py",
        f"{EXPORT}/tolerance/README.md", f"{EXPORT}/tolerance/*/*.txt",
        "scripts/pbqp_tolerance.py", "scripts/pbqp_discovery.cpp",
        f"{EXPORT}/consensus/README.md", f"{EXPORT}/consensus/*/*.txt",
        f"{EXPORT}/discovery/README.md", f"{EXPORT}/discovery/*/*.txt",
        "scripts/pbqp_loss_bound.py", "scripts/pbqp_replay_sample.py", "scripts/pbqp_check_single.py",
        "scripts/pbqp_order_race.py", "scripts/pbqp_gram.py", "scripts/pbqp_pivot.py",
        f"{EXPORT}/compact/README.md", f"{EXPORT}/compact/*/*.txt",
        "scripts/pbqp_compact.cpp", "scripts/pbqp_fit.py", "scripts/pbqp_integer_check.py",
        "docs/pbqp-fitting.md", "scripts/pbqp_layer_test.py",
        "scripts/pbqp_retain.py", "scripts/pbqp_retain_test.py",
        f"{EXPORT}/compact/taef1/layer.npz",
        "scripts/pbqp_pivot.cpp", "scripts/pbqp_folded.cpp", "scripts/pbqp_recombine.cpp",
        DATA+"pbqp-geometry/compact/*/sample.npz",
        DATA+"pbqp-geometry/compact/single/*/single.json", f"{RACES}/*/race.json",
        "docs/pbqp-witness.html", "docs/pbqp-portfolio.html",
        "scripts/pbqp_cutoff_check.py", "scripts/pbqp_joint_cuts.py", f"{RACES}/cutoffs/*.json",
        f"{RACES}/*/races.json", f"{EXPORT}/**/*.json", f"{RACES}/beams/*/beam.json",
    ),
)


LAYOUT = Kit(
    "Kernel Dispatch for Neural Network Inference with Limited Precision Lookahead",
    """Open docs/layout-recovery.html and inspect an unavailable precision mask.
The excess compares the same completed plan before and after commitment.
Use Restart to test a different prefix. No model or internet connection is needed.

Open docs/layout-stream.html to edit the precision plan, decode its 37 bits
one packet at a time and compare the selected route with the offline optimum.
Open docs/layout-flag.html locally to choose a layout before revealing
the next token precision. Replay the two requests from this directory.

    python scripts/layout_release.py axis-1-1 --word 000110000000
    python scripts/layout_release.py axis-1-1 --word 000100000000

Compare implementation 22 with 18 at block four. Check the scheduled bits,
the worst modeled excess under two profiles, and the later measurements.
The physical replay check recomputes routes and checks the recorded
comparison results. It does not execute neural networks or remeasure costs.
Checks 10 to 13 verify the one-shot message count, preview tradeoff, packed
dispatcher and one physical replay record per message. Check 14 verifies each positive
loss threshold and the adjacent infeasible budget one nanosecond lower.
Checks 15 to 17 test jointly encoded precision words, calendar feasibility
and the packed bitstream decoder. These use the same cost tables.
Check 18 verifies a sharp first-read guarantee independent of the tables.
Checks 19 and 20 verify byte packets and a measured counterexample to
all fixed placements of the raw flags with arbitrary auxiliary bits.
Check 21 verifies minimum complete path suites, including the cut witnesses.
Checks 22 to 27 compare sender partitions with decoding trees, measure
source lookahead before and after packet reassignment, check the bounded
encoder image and summarize CPU costs. Timing samples are inputs.
Checks 28 to 31 verify three-request senders at the minimum initial
lengths for 37 bits. Check 30 prices 86 triplets excluding a systematic
code at those budgets. Check 31 also reads the paired timing records.
See reports/statistics/2026-12-28-layout-dispatch/advice/source/clustered/README.md for details.
Check 32 verifies the exact sender lookahead over all five-byte calendars.
Check 33 separates future kernel prices from unread precision requests.
Check 34 verifies price lookahead under independent changes at each block.
Check 35 verifies the largest precision repertoire at delay two. See
reports/statistics/2026-12-28-layout-dispatch/alphabets.md for the restrictions.
Checks 36 to 40 optimize masks when every choice must be immediate.
See reports/statistics/2026-12-28-layout-dispatch/immediate/README.md
for the independent path bound, live executions and changing prices.
Checks 41 to 43 compare prefix-dependent menus and verify FP32 recovery.
Check 44 distinguishes individual and common budgets for recovery.
Check 45 validates the ImageNet labels, reproduces the selected routes
and summarizes paired inference measurements on Imagenette.
Check 46 compares worst additional FP32 work. Check 47 compiles the
largest common request language for known launch profiles. Check 48
audits pointwise schedules over all 4,096 binary veto streams.
Checks 49 to 51 test single replacements, optimize the set of streams
with a price-safe change and audit the cheapest fixed schedules. Run `python -B -S scripts/layout_deploy.py`
to compile the byte tables and print a trace. Use --votes 100001111000
to change the approval stream. Check 52 verifies the deployed schedules,
replays matched votes and reports predictions and physical timing.
Check 53 allows the reference votes to change after the first different
mask. Use `python -B -S scripts/layout_feedback_table.py` for that contract.
For your own chain, follow docs/layout-apply.md. Start with
`python -B -S scripts/layout_apply.py docs/layout-prices.json --profile demo --votes 10`.
Check 54 erases the last optional vote, verifies every resulting stream
and checks the recorded predictions on 5000 other images.
Check 55 tests the greedy rule before policy synthesis for a binary choice.
Use `python -B -S scripts/layout_greedy.py docs/layout-prices.json --mask 1`.
Check 56 charges the recorded setup time and compares fresh greedy policies.
Check 57 verifies the attainable change count with a cap on extra tests.
Check 58 compares observation alone, a single change and continuation on the same images.
Check 59 admits optional tests throughout the chain and audits all fixed whole-block plans.
Check 60 compares local and compiled choices on all remaining training images.
Check 61 prices one insertion after earlier kernel choices have become irrevocable.
Check 62 tests each resulting allowance and the paired execution records.
Check 63 verifies the price margin of the frozen one-change policy and
reconstructs paired speedups for repeated image measurements.
Check 64 audits the schedules, test counts, prediction changes and timings
on four networks. See reports/statistics/2026-12-28-layout-dispatch/transfer/README.md.
See reports/statistics/2026-12-28-layout-dispatch/labeled/policies/README.md.
See reports/statistics/2026-12-28-layout-dispatch/recovery/README.md.""",
    (
        ("Shared release barriers", "layout_calendar_test", f"{DISPATCH}/calendar/calendar.json"),
        ("Flag deadlines", "layout_advance_check", f"{DISPATCH}/advance/advance.json"),
        ("All legal replies", "layout_release_test"),
        ("Physical replay records", "layout_replay_records"),
        ("Hidden prices", "layout_hidden_check"),
        ("Fixed mixtures", "layout_weight_check"),
        ("Later prices", "layout_chronology_check", f"{DISPATCH}/chronology"),
        ("Timing margins", "layout_drift", f"{DISPATCH}/drift/drift.json"),
        ("Full-preview ceiling", "layout_ceiling", f"{DISPATCH}/drift/drift.json",
         f"{DISPATCH}/drift/ceiling.json"),
        ("Minimum messages", "layout_advice_test", f"{DISPATCH}/advice/advice.json"),
        ("Preview tradeoff", "layout_message_windows", f"{DISPATCH}/advice/windows.json"),
        ("Packed table", "layout_message_table", f"{DISPATCH}/advice/packed.json"),
        ("Message replay", "layout_message_records", f"{DISPATCH}/advice/execution"),
        ("Bits and regret", "layout_loss_check", f"{DISPATCH}/advice/loss.json"),
        ("Joint calendar", "layout_joint_check", f"{DISPATCH}/advice/joint.json"),
        ("Decoding trees", "layout_joint_brute"),
        ("Joint decoder", "layout_joint_table", f"{DISPATCH}/advice/joint.json",
         f"{DISPATCH}/advice/joint-table.json"),
        ("Uniform first-read bound", "layout_joint_bound"),
        ("Byte capacity", "layout_joint_bytes", f"{DISPATCH}/advice/bytes.json"),
        ("Raw flags", "layout_byte_conflicts", f"{DISPATCH}/advice/cubes.json"),
        ("Complete test suites", "layout_suite_records", f"{DISPATCH}/advice/suites"),
        ("Sender partitions", "layout_sender_cells_test"),
        ("Source lookahead", "layout_sender", f"{DISPATCH}/advice/source/sender.json"),
        ("Regrouped paths", "layout_regrouped", f"{DISPATCH}/advice/source/regrouped.json"),
        ("Flexible ranks", "layout_bounded", f"{DISPATCH}/advice/source/bounded.json"),
        ("Sender image", "layout_source", f"{DISPATCH}/advice/source/bounded.json",
         f"{DISPATCH}/advice/source/source.json"),
        ("Endpoint cost", "layout_source_records", f"{DISPATCH}/advice/source"),
        ("Three-request packing", "layout_clusters", f"{DISPATCH}/advice/source/clustered/clusters.json"),
        ("37-bit image", "layout_source", f"{DISPATCH}/advice/source/clustered/clusters.json",
         f"{DISPATCH}/advice/source/clustered/source.json"),
        ("Systematic lower bound", "layout_hint_cut", f"{DISPATCH}/advice/source/clustered/triangles.json"),
        ("Joint optimality", "layout_cluster_check", f"{DISPATCH}/advice/source/clustered"),
        ("Five free byte times", "layout_byte_sender", f"{DISPATCH}/advice/source/calendar.json"),
        ("Future prices", "layout_price_check", f"{DISPATCH}/backlog/horizon.json",
         f"{DISPATCH}/backlog/local.json"),
        ("Blockwise prices", "layout_mixture_check", f"{DISPATCH}/backlog/enumeration.json",
         f"{DISPATCH}/backlog/mixtures.json"),
        ("Precision repertoires", "layout_alphabet_check"),
        ("Fixed flags", "layout_feedback", f"{DISPATCH}/feedback.json"),
        ("Immediate synthesis", "layout_synthesis", f"{DISPATCH}/synthesis.json"),
        ("Upper bound from eight profiles", "layout_conflict_bound"),
        ("Input-dependent execution", "layout_immediate_check"),
        ("Arbitrary price sequences", "layout_switching", f"{DISPATCH}/immediate/switching.json"),
        ("Conditional menus", "layout_branches", f"{DISPATCH}/recovery/branches.json"),
        ("Recovery paths", "layout_recovery", f"{DISPATCH}/recovery/recovery.json"),
        ("Packed dispatch", "layout_guard_test", f"{DISPATCH}/recovery/guard.json"),
        ("Individual and common budgets", "layout_union", f"{DISPATCH}/recovery/union.json"),
        ("Labeled activation feedback", "layout_guard_check"),
        ("Worst extra FP32 work", "layout_service", f"{DISPATCH}/recovery/service.json"),
        ("Portable precision menus", "layout_portable", f"{DISPATCH}/recovery/portable.json"),
        ("Pointwise upgrades", "layout_upgrade", f"{DISPATCH}/recovery/upgrade.json"),
        ("Price of a replacement", "layout_price_guard", f"{DISPATCH}/recovery/price-check.json"),
        ("Viable first changes", "layout_dominance", f"{DISPATCH}/recovery/dominance.json"),
        ("Minimum price fixed schedules", "layout_cheapest", f"{DISPATCH}/recovery/cheapest.json"),
        ("Deployed schedules", "layout_veto_check"),
        ("Feedback-dependent requests", "layout_reactive", f"{DISPATCH}/recovery/reactive.json"),
        ("Vetoes at protected positions", "layout_protection_check"),
        ("Greedy comparisons before synthesis", "layout_greedy_check"),
        ("Calibration to execution on one host", "layout_onboard_check"),
        ("Paid activation tests in a fixed FP32 suffix", "layout_tail_check"),
        ("Measuring a single additional activation test", "layout_query_check"),
        ("Optional tests between mandatory commitments", "layout_insertions_check"),
        ("Local rules on separate images", "layout_hand_check"),
        ("Price of preserving an issued prefix", "layout_prefix_loss_check"),
        ("Replaying all one-switch prices", "layout_switch_check"),
        ("Stability of the one-change policy", "layout_margin_check"),
        ("Precision and activation test costs across four classifiers", "layout_transfer_check"),
    ),
    (
        *(f"scripts/layout_{part}.py" for part in (
            "advice", "advance", "budgets", "calendar", "chronology", "compatibility", "controllers",
            "backlog", "price_horizon", "local_prices", "cuts", "hidden", "lookahead", "release", "table",
            "message_loss", "message_game", "message_sets", "joint_stream", "suite",
        )),
        "docs/layout-flag.html", "scripts/pbqp_kernel_plan.py",
        f"{REPLAY}/*-?-?.json", f"{DISPATCH}/chronology/*-?.json",
        f"{DISPATCH}/launch/launch.json", f"{DISPATCH}/controllers/controllers.json",
        f"{DISPATCH}/hidden/hidden.json", f"{DISPATCH}/mixtures/mixtures.json",
        f"{DISPATCH}/advance/execution/*-?-?.json", f"{DISPATCH}/advice/execution/*-?-?.json",
        f"{DISPATCH}/advice/suites/*-?-?.json",
        "scripts/layout_sender_cells.py", "scripts/layout_compile.py",
        "scripts/layout_source_input.py", "scripts/layout_source_time.cpp",
        f"{DISPATCH}/advice/source/*.csv", f"{DISPATCH}/advice/source/environment.txt",
        f"{DISPATCH}/backlog/prices.md", f"{DISPATCH}/backlog/mixtures.md",
        "scripts/layout_price_mixtures.py", "scripts/layout_alphabets.py",
        f"{DISPATCH}/alphabets.json", f"{DISPATCH}/alphabets.md",
        "scripts/layout_guard.py", f"{DISPATCH}/recovery/README.md", f"{DISPATCH}/recovery/prices.md",
        "scripts/layout_veto.py", "scripts/layout_deploy.py", "scripts/layout_feedback_table.py",
        "scripts/layout_protect.py", "scripts/layout_apply.py", "scripts/layout_apply_test.py",
        "scripts/layout_switch_table.py",
        "docs/layout-switch.json", "scripts/layout_prefix_loss.py",
        "scripts/layout_hand_rules.py",
        "scripts/layout_transfer.py", "scripts/layout_bands.py", "scripts/layout_band_comparison.py",
        "scripts/layout_earliest.py", "scripts/layout_regret.py",
        f"{DISPATCH}/transfer/README.md", f"{DISPATCH}/transfer/summary.json",
        f"{DISPATCH}/transfer/*/*.json", f"{DISPATCH}/transfer/*/*.jsonl.gz",
        f"{DISPATCH}/transfer/*/*.txt",
        "scripts/layout_insertions.py", "scripts/layout_tail.py", "scripts/layout_onboard.py", "scripts/layout_greedy.py", "docs/layout-prices.json", "docs/layout-apply.md",
        f"{DISPATCH}/labeled/policies/README.md",
        f"{DISPATCH}/labeled/README.md", f"{DISPATCH}/labeled/**/*.json",
        f"{DISPATCH}/labeled/**/*.txt", f"{DISPATCH}/labeled/**/*.gz",
        "scripts/layout_immediate.py", f"{DISPATCH}/immediate/*",
        f"{DISPATCH}/feedback.json", f"{DISPATCH}/synthesis.json",
        f"{DISPATCH}/advice/source/README.md", f"{DISPATCH}/advice/source/calendar.md",
        f"{DISPATCH}/advice/source/clustered/*.csv",
        f"{DISPATCH}/advice/source/clustered/environment.txt",
        f"{DISPATCH}/advice/source/clustered/README.md",
    ),
)


def collect(kit):
    patterns = set(kit.files) | {"LICENSE"}
    for _, script, *args in kit.checks:
        patterns.add(f"scripts/{script}.py")
        patterns.update(arg for arg in args if arg.endswith(".json"))
    for pattern in sorted(patterns):
        paths = sorted(BASE.glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for path in paths:
            yield path.relative_to(BASE).as_posix(), path.read_bytes()


def write_kit(name, kit, output, revision):
    files = dict(collect(kit))
    if name == "pbqp":
        with TemporaryDirectory() as scratch:
            view = Path(scratch)/"pbqp-stopping.html"
            subprocess.run([sys.executable, "-I", "-S", str(BASE/"scripts/review_stops.py"),
                            str(view)], check=True)
            files["docs/"+view.name] = view.read_bytes()
    elif name == "layout":
        with TemporaryDirectory() as scratch:
            view = Path(scratch)/"layout-stream.html"
            subprocess.run([sys.executable, "-B", "-E", "-S",
                            str(BASE/"scripts/layout_joint_view.py"), str(view)], check=True)
            files["docs/"+view.name] = view.read_bytes()
            view = Path(scratch)/"layout-recovery.html"
            subprocess.run([sys.executable, "-B", "-E", "-S",
                            str(BASE/"scripts/layout_guard_view.py"), str(view)], check=True)
            files["docs/"+view.name] = view.read_bytes()
    files["verify.py"] = (BASE/"scripts/review_verify.py").read_bytes()
    help_text = f"""# {kit.title}

Extract the entire archive and run `python verify.py` with Python 3.12.
The checks use the standard library only. Allow several minutes.
For the list of individual checks run `python verify.py --list`.

{kit.scope}

[Source and full experimental procedures](https://github.com/Vokerlee/tensor-inference-experiments/tree/{revision})
"""
    files["README.md"] = help_text.encode()
    manifest = dict(revision=revision, checks=kit.checks,
                    sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    files["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode()
    archive = output/f"{name}-verification.zip"
    with ZipFile(archive, "w") as bundle:
        for path, content in sorted(files.items()):
            bundle.writestr(ZipInfo(path), content, compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as work:
        with ZipFile(archive) as bundle:
            bundle.extractall(work)
        subprocess.run([sys.executable, "-I", "-S", "verify.py"], cwd=work, check=True)
    print(archive, sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("paper", choices=("pbqp", "layout"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True)
    write_kit(args.paper, PBQP if args.paper == "pbqp" else LAYOUT, args.output, commit.strip())
