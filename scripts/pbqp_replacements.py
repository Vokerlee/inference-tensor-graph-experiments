"""Evaluate measured, budget-neutral replacements around a strong decoder plan."""

import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pbqp_capture import Capture, NAMES
from pbqp_decoder import CALIBRATION, inputs
from pbqp_groups import coefficients
from pbqp_uniform import additive, contrast


def replacements(seed, weights, unary):
    """Offer up to two low-cost moves per volume, selected before any new probes."""
    domains = []
    for weight in sorted(set(weights)):
        sites = [i for i, w in enumerate(weights) if w == weight]
        moves = []
        for i, j in itertools.permutations(sites, 2):
            a, b = seed[i], seed[j]
            if a == 2 or b == 0:
                continue
            delta = int(unary[i, a+1] + unary[j, b-1] - unary[i, a] - unary[j, b])
            assert delta >= 0
            moves.append((delta, i, j))
        if moves:
            domains.append([None, *sorted(moves)[:2]])
    return domains


def bits(seed, weights, domains, labels):
    plan = list(seed)
    for choices, a in zip(domains, labels, strict=True):
        if a:
            _, i, j = choices[a]
            plan[i] += 1
            plan[j] -= 1
    assert min(plan) >= 0 and max(plan) <= 2
    assert sum(k*w for k, w in zip(plan, weights, strict=True)) == sum(weights)
    return [8-2*k for k in plan]


def fit(labels, measured):
    """Möbius expansion of observed changes through order two."""
    zero = (0,)*len(labels[0])
    base = measured[zero]
    unary, pair = {}, {}
    for x, val in sorted(measured.items(), key=lambda row: sum(bool(a) for a in row[0])):
        support = tuple((i, a) for i, a in enumerate(x) if a)
        if len(support) == 1:
            unary[support[0]] = val-base
        elif len(support) == 2:
            pair[support] = val-base-sum(unary[k] for k in support)

    def cost(x, joint=True):
        chosen = [(i, a) for i, a in enumerate(x) if a]
        pred = base + sum(unary[k] for k in chosen)
        if joint:
            pred += sum(pair[k] for k in itertools.combinations(chosen, 2))
        return pred

    assert all(abs(cost(x)-y) < 1e-13 for x, y in measured.items())
    return cost


def select(run, source):
    weights, unary, _ = coefficients(source, 3)
    seed = additive(weights, unary)
    domains = replacements(seed, weights, unary)
    labels = list(itertools.product(*(range(len(d)) for d in domains)))
    assert 1 <= len(labels) <= 729
    observed = {}

    def measure(x):
        if x not in observed:
            values = run.error(bits(seed, weights, domains, x))
            observed[x] = values.square().mean(dim=1).tolist()
        return float(np.mean(observed[x]))

    start = time.perf_counter_ns()
    measured = {x: measure(x) for x in labels if sum(bool(a) for a in x) <= 2}
    probe_ns = time.perf_counter_ns()-start
    start = time.perf_counter_ns()
    cost = fit(labels, measured)
    chosen = dict(seed=labels[0], single=min(labels, key=lambda x: cost(x, False)),
                  best_probe=min(measured, key=measured.get), pair=min(labels, key=cost))
    solve_ns = time.perf_counter_ns()-start
    # Charge all unseen proposals, including rejected proposals. Both rules can fall
    # back to the best measured one- or two-group plan after one verification.
    start = time.perf_counter_ns()
    for key in ("single", "pair"):
        chosen["checked_"+key] = min((chosen["best_probe"], chosen[key]), key=measure)
    extra_ns = time.perf_counter_ns()-start
    results = {
        key: dict(labels=x, bits=bits(seed, weights, domains, x),
                  predicted=cost(x), calibration=measure(x), errors=[])
        for key, x in chosen.items()
    }
    return dict(domains=domains, profiles=[dict(labels=x, mse=v) for x, v in observed.items()],
                fitted_points=len(measured), combinations=len(labels), results=results,
                probe_ns=probe_ns, solve_ns=solve_ns, verification_ns=extra_ns)


@torch.inference_mode()
def main(models, root, images, dest):
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD, Block

    dest.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    capture = root / "2026-12-27-pbqp-sat/capture"
    manifest = json.loads((capture / "manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name]
    val = root / "2026-12-27-pbqp-uniform"

    def network(name):
        return TAESD(str(models / f"{name}_encoder.pth"), str(models / f"{name}_decoder.pth")).eval()

    batch = inputs(models, CALIBRATION)
    selected = {}
    for name in NAMES:
        run = Capture(network(name), batch, Block)
        source = json.loads((capture / f"{name}.json").read_text())
        assert run.shapes == source["shapes"]
        selected[name] = select(run, source)
        print(name, "frozen", selected[name]["fitted_points"], flush=True)

    files = sorted(images.glob("*.jpg"))
    assert len(files) == 100
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert hashes == json.loads((val / "manifest.json").read_text())
    for name, spec in selected.items():
        net = network(name)
        results = spec["results"]
        ref = json.loads((val / f"{name}.json").read_text())["results"]["independent"]
        assert results["seed"]["bits"] == ref["bits"]
        for start in range(0, len(files), 4):
            names = " ".join(path.name for path in files[start:start+4])
            run = Capture(net, inputs(images, names), Block)
            cache = {}
            for row in results.values():
                key = tuple(row["bits"])
                if key not in cache:
                    cache[key] = run.error(key).square().mean(dim=1).tolist()
                row["errors"].extend(cache[key])
        for key, row in results.items():
            row["mse"] = float(np.mean(row["errors"]))
            row["versus"] = {k: contrast(row["errors"], results[k]["errors"])
                             for k in ("seed", "single", "best_probe", "checked_single")}
        spec["prior_seed_mse"] = ref["mse"]
        print(name, {k: v["mse"] for k, v in results.items()}, flush=True)
        (dest / f"{name}.json").write_text(json.dumps(spec)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
