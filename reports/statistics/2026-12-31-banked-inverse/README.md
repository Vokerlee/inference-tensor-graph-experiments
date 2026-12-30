# A five-word inverse through two banks

[Predictions](../../../data/banked-inverse-20261231/README.md) ·
[Checker](../../../scripts/verify_banked_inverse.py) · [Counts and traces](banked-inverse.json)

## Decision

Keep the [eight-word inverse](../2026-12-31-interval-return/README.md)
when every byte costs the same and return storage fits. Under a tighter
return-memory limit the new five-word inverse takes 544 KiB rather
than 704 KiB at the same peak private bandwidth. It needs a third
private word and a controlled swap on writeback. It leaves the
matrix issue count unchanged. Selection by result traffic alone
would miss the increase in private activity.

| Words per tile and column | Private KiB | Result KiB | Reserved total KiB | Result writes MiB | Private read + write MiB | Combined movement MiB | Modeled ticks |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 64 | 512 | 704 | 32 | 80 | 144 | 134851 |
| 7 | 64 | 448 | 640 | 28 | 104 | 160 | 134853 |
| 5 | 96 | 320 | 544 | 20 | 112 | 152 | 134853 |

Total storage includes the same 128 KiB for staging, tags, bias
and registers as before. Combined movement includes one result
read per write plus both directions of private access. It excludes
unchanged upstream and final output traffic. These are counts of
256-byte accesses with inactive words gated. They are not an energy
measurement. The previous full inverse uses only 512 KiB total
and 16 MiB of writes but its dense private port is twice as wide.

Suppose a private vector read plus write costs P and a result
vector read plus write costs B. Count per tile. The three costs
are 10P + 8B, 13P + 7B and 14P + 5B. At equal private prices the
five-word path beats eight in movement cost exactly when 3B > 4P.
Seven beats eight only for B > 3P. It cannot beat both if all fit.
Seven still fits a 64 KiB private budget and 640 KiB total where
the other two fail respective limits. If depth changes private
prices use 14P5 − 10P8 < 3B for five versus eight. Charge different
arithmetic and routing separately.

## Placement

Use the [previous indices](../2026-12-31-interval-return/README.md)
for the clockwise sequence of central and edge terms, numbered
zero to seven. The five-word order is 0,1,6,2,3,7,4,5. It permutes
whole panels so the same pair orientation, converter and operand
calendar work. Place three registers in two banks. Location 0 is
alone in one bank and 1 and 2 share another. Each location holds
a vector for each of 128 tiles. Split both banks by tile parity,
giving two single-port arrays of 64 rows and two of 128 rows.

| Event | Register pair | Names in locations 0,1,2 after the event |
|---|---|---|
| Start | — | a,b,s |
| C0 | a,b | b,a,s |
| E0 | b,s | b,a,s |
| C3 | a,b | a,b,s |
| C1 | a,s | s,b,a |
| E1 | b,s | s,b,a |
| E3 | a,s | a,b,s |
| C2 | a,b | a,b,s |
| E2 | a,s | a,b,s |

Names reserve places even when dead. Every pair occurs, so all
eight fixed binary assignments fail. Keep a member of both the
present pair and the next pair in location 0 after the update.
Only updated outputs can change locations. The idle name always
stays put. The checker reads the physical location, tracks its
writer, suppresses unused reads and writes, and compares each
decoded integer with direct correlation. The resulting 8,388,608
bytes match the archived hash for all three programs.

## Calendar and limitations

After each packed return, read the private words at offset 5 and
write at 10 for the new programs or 8 for the old one. In the new
paths allow two dependent levels of modular additions between
read and write, with separate parallel operations and multiplexing.
No timing closure is assumed. The tile parity differs between
simultaneous reads and writes. The peak is 512 bytes per direction.
Using one parity fails. Two single-port result banks take alternating
groups of 128 tiles. Write one vector per tile in each selected
panel, including one pending word at the first event of the next
group or the drain. Gather one tick after the last group write.
An earlier gather by one tick collides. The consumer reads the
selected words consecutively within each eight-tick tile period.
It retains the 19-tick gather-to-store offset including scale
restoration. At most 327 scale tags are live.

This is an architectural schedule for one designed activation
stream and one trained W4 decoder bank, not a latency measurement
or a model-quality comparison. The trace validates sufficiency.
No lower bound for all trained-input programs follows.

## Reproduction

[Checker revision](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/d7b061757dffda06ce1c83fe84fd80f57d347b3e) ·
[Hosted execution](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52858096641) ·
[Workflow](../../../.github/workflows/banked-inverse.yml)

From the repository root with the pinned NumPy and Python 3.12.16,
set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1 and run
`python -B scripts/verify_banked_inverse.py`. Compare the generated
`banked-inverse.json` with this directory. The checker validates
the parent SHA-256, its upstream schedule and trained code digest,
and uses the same bounded remote tensor reader. No checkpoint is
stored. The expected output file SHA-256 is
`afc59d485d30bd55bb5f02a9b5476608ba002f54d3f9855e50bed4483b561a84`.
