"""Audit the recorded transfer trials with the Python standard library only."""
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
import random
from statistics import median, quantiles
import sys

from layout_band_comparison import check_small_example, compare_menus
from layout_bands import MENUS, compare_alphabets, compile_bands, restrict
from layout_regret import solve as minimax
from layout_transfer import compile_trial, describe, immediate_route, local_rule, make_game

TRANSFER = Path("reports/statistics/2026-12-28-layout-dispatch/transfer")
NETWORKS = ("convnext", "deit", "mobile", "resmlp")


def canonical(record):
    return json.loads(json.dumps(record))


def optimal(profile):
    """Minimize over raw options without pruning or reusing the compiler DP."""
    @lru_cache(maxsize=16384)
    def solve(word, budget):
        states = {(profile["start"], 0): 0}
        for m, prices in zip(word, profile["costs"], strict=True):
            values = {}
            for k, (request, f) in enumerate(profile["options"]):
                if m != request and m is not None:
                    continue
                for (p, used), cost in states.items():
                    key = f, used + int(request != 0)
                    if key[1] > budget:
                        continue
                    v = cost + prices[k][p]
                    values[key] = min(values.get(key, v), v)
            states = values
        return min(v + profile["terminal"][p] for (p, _), v in states.items())
    return solve


def charges(profile, path):
    layout = profile["start"]
    total = 0
    for prices, k in zip(profile["costs"], path, strict=True):
        assert type(k) is int and 0 <= k < len(prices)
        total += prices[k][layout]
        layout = profile["options"][k][1]
    return total + profile["terminal"][layout]


def check_binary(info, game, oracle):
    n = len(game[0])
    plan, policy = compile_trial(game)
    for name in ("fixed", "alternate"):
        plan[name+"_route"] = immediate_route(game, policy, plan[name])
    assert canonical(plan) == info["schedule"]
    free = (None,)*(n-1) + (0,)
    assert plan["fixed_ns"] == oracle(free, n//4)
    assert plan["extra"][0] == oracle(free, n//4+1)
    assert plan["alternate_ns"] <= plan["fixed_ns"]
    local = local_rule(game)

    def verify(key, word, route, row):
        if key == "fp32":
            assert not any(word)
        elif key in ("fixed", "always", "extra"):
            expected = dict(fixed=plan["fixed"], always=plan["alternate"], extra=plan["extra"][1])
            assert word == expected[key]
        elif key != "aggressive":
            assert key in ("compiled", "local")
            assert word in (plan["fixed"], plan["alternate"])
        if key in ("aggressive", "local", "compiled"):
            rule = policy if key == "compiled" else local
            assert immediate_route(game, rule, word) == route
        return key not in ("local", "aggressive")

    return verify


def all_prefixes(profile, menus, table):
    """Check all four input bands at every cut against all raw competitor paths.

    At equal dispatcher state, actual layout and competitor layout, only
    the greatest prefix difference can affect the future maximum.
    """
    options = profile["options"]
    start = profile["start"]
    tail = [profile["terminal"]]
    for prices in reversed(profile["costs"]):
        tail.append([min(row[p] + tail[-1][f]
                         for (m, f), row in zip(options, prices, strict=True) if not m)
                     for p in (0, 1)])
    tail.reverse()
    frontier = {(0, start, start): 0}
    for i, prices in enumerate(profile["costs"]):
        following = {}
        for (state, p, q), diff in frontier.items():
            ask, choices = table[state]
            assert ask == (len(set(choices)) != 1)
            for menu, (k, successor) in zip(menus, choices, strict=True):
                m, f = options[k]
                assert m in menu and (not m or i < len(profile["costs"])-1)
                assert prices[k][p] + tail[i+1][f] <= tail[i][p]
                for j, (other, g) in enumerate(options):
                    if m != other:
                        continue
                    key = successor, f, g
                    delta = diff + prices[k][p] - prices[j][q]
                    following[key] = max(following.get(key, delta), delta)
        assert following and max(d + tail[i+1][f] - tail[i+1][g]
                                 for (_, f, g), d in following.items()) == 0
        frontier = following
    assert all(state is None for state, _, _ in frontier)


def check_bands(info, game):
    tables, feasible = compile_bands(game)
    assert canonical(tables) == info["tables"] and feasible == info["feasible"]
    for method, table in tables.items():
        all_prefixes(info["profiles"][0], MENUS[method], table)

    def verify(key, word, route, row):
        state = 0
        observed = iter(row[3])
        for i, k in enumerate(route):
            ask, choices = tables[key][state]
            cell = 0
            if ask:
                index, ratio = next(observed)
                assert index == i and ratio >= 1
                cell = bisect_left(info["levels"][i], ratio)
            pick, state = choices[cell]
            assert k == pick
        assert state is None and next(observed, None) is None
        return True
    return verify


def check_profile(profile, graded):
    n = len(profile["costs"])
    assert 0 < n <= 18 and len(profile["error"]) == n
    assert len(profile["terminal"]) == 2 and profile["terminal"][profile["start"]] == 0
    assert all(len(row) == len(profile["options"]) for row in profile["costs"])
    assert all(len(v) == 2 and min(v) > 0 for row in profile["costs"] for v in row)
    assert set(m for m, f in profile["options"]) == set(range(4 if graded else 2))
    if graded:
        assert canonical(compare_alphabets(profile)) == profile["menus"]
    else:
        assert canonical(describe(make_game(profile))) == profile["lookahead"]


def read_run(folder, name, graded, smoke=False):
    info = json.loads((folder/f"{name}.json").read_bytes())
    assert info["model"] == name
    primary, repeat = info["profiles"]
    assert (primary["seed"], repeat["seed"]) == ((293, 923) if graded else (193, 823))
    assert primary["options"] == repeat["options"]
    assert primary["start"] == repeat["start"]
    for entry in (primary, repeat):
        check_profile(entry, graded)
    game = make_game(primary)
    n = len(game[0])
    assert len(info["train"]) == len(info["observations"]) == 100
    assert len(set(t[1] for t in info["train"])) == 10
    assert set(Counter(item[1] for item in info["train"]).values()) == {10}
    ranks = (49, 74, 89) if graded else (74,)
    columns = list(zip(*info["observations"], strict=True))
    assert len(columns) == n
    for j, values in enumerate(columns):
        levels = [sorted(values)[p] for p in ranks]
        assert info["levels"][j] == (levels if graded else levels[0])
    n_images = 10 if smoke else 300 if graded else 500
    assert len(info["test"]) == n_images
    assert n == dict(mobile=16, convnext=18, deit=12, resmlp=12)[name]
    assert len(set(t[0] for t in info["test"]+info["train"])) == n_images+100
    assert set(Counter(item[1] for item in info["test"]).values()) == {n_images//10}
    solve = optimal(primary)
    verifier = check_bands(info, game) if graded else check_binary(info, game, solve)
    runs = []
    methods = list(MENUS) if graded else ["fp32", "fixed", "extra", "always",
                                         "local", "compiled", "aggressive"]
    rng = random.Random(6873 if graded else 4813)
    with gzip.open(folder/f"{name}.jsonl.gz", "rt") as source:
        for record, test in zip(source, info["test"], strict=True):
            image, label, reps = json.loads(record)
            assert [image, label] == test[:2]
            assert len(reps) == info["repeats"] == (1 if smoke else 2 if graded else 3)
            for rep in reps:
                rng.shuffle(methods)
                assert list(rep) == methods
                for k, row in rep.items():
                    assert row[0] > 0 and row[1:] == reps[0][k][1:]
            rowset = {}
            for key, row in reps[0].items():
                _, top, path = row[:3]
                assert 0 <= top < 1000
                word = tuple(primary["options"][k][0] for k in path)
                assert word[-1] == 0 and len(word) == n
                assert row[-1] == [charges(p, path) for p in (primary, repeat)]
                gap = row[-1][0] - solve(word, n)
                assert gap >= 0
                if verifier(key, word, path, row):
                    assert gap == 0
                if graded:
                    prices = [solve(word[:i] + (0,)*(n-i), n) for i in range(n+1)]
                    assert all(a >= b for a, b in zip(prices, prices[1:]))
                rowset[key] = dict(time=median(rep[key][0] for rep in reps),
                                   top=top, correct=int(label == top), path=path,
                                   word=word, prices=row[-1], excess=gap,
                                   probes=row[3] if graded else [])
            runs.append(rowset)
    return info, runs


def observation_budget(rows, key):
    """Uniform fee in profile ns that exactly spends the observed kernel savings."""
    savings = [r["fp32"]["prices"][0] - r[key]["prices"][0] for r in rows]
    calls = [len(r[key]["probes"]) for r in rows]
    assert min(savings) >= 0
    return dict(calls=sum(calls), saving_ns=sum(savings),
                fee_ns=sum(savings)//sum(calls) if sum(calls) else None,
                paid_without_saving=sum(c > 0 and not s for c, s in zip(calls, savings)))


def paired(rows, baseline, key):
    # The median is taken over within-image ratios of repeat medians.
    reference = [row[baseline] for row in rows]
    method = [row[key] for row in rows]
    cases = list(zip(reference, method, strict=True))
    ratios = [r["time"] / t["time"] for r, t in cases]
    modes = Counter(m for x in method for m in x["word"])
    q1, _, q3 = quantiles(ratios, method="inclusive")
    return dict(iqr=[round(q1, 5), round(q3, 5)],
                median_ms=round(median(r["time"] for r in method)/1e6, 4),
                ratio=round(median(ratios), 5), faster=sum(x > 1 for x in ratios),
                correct=sum(t["correct"] for t in method),
                changes=sum(r["top"] != t["top"] for r, t in cases),
                gains=sum(t["correct"] > r["correct"] for r, t in cases),
                losses=sum(t["correct"] < r["correct"] for r, t in cases),
                words=sum(r["word"] != t["word"] for r, t in cases),
                excess=sum(t["excess"] > 0 for t in method),
                above=[sum(t["prices"][i] > r["prices"][i] for r, t in cases)
                       for i in (0, 1)],
                modes=[modes[j] for j in range(4)])


def losses(profile, graded):
    """Price a missing request and bound the advantage over an unplanned local policy."""
    curves = {}
    game = make_game(profile)
    options = dict(binary=[0, 1])
    if graded:
        options.update(partial=[0, 1, 2], bfloat=[0, 1, 3], all=[0, 1, 2, 3])
    for key, labels in options.items():
        report = profile["menus"][key] if graded else profile["lookahead"]
        h = max(map(int, report["peak"]))
        reduced = restrict(game, labels)
        values = [minimax(*reduced, i)["excess_ns"] for i in range(min(h, 3)+1)]
        assert all(a >= b for a, b in zip(values, values[1:]))
        assert values[0] <= report["greedy"]["greedy_gap_ns"]
        for v, pair in zip(values, report["certificates"]["conflicts"]):
            assert v >= pair["margin_ns"] > 0
        assert (values[-1] == 0) == (h <= 3)
        curves[key] = values
    return curves


def summarize(info, rows, graded):
    reference = "fp32" if graded else "fixed"
    result = {k: paired(rows, reference, k) for k in sorted(rows[0])}
    cert = result["graded" if graded else "compiled"]
    assert cert["above"][0] == 0
    if not graded:
        for key in ("local", "always", "extra"):
            result["compiled_vs_"+key] = paired(rows, key, "compiled")
        result["site"] = None if info["schedule"]["site"] is None else info["schedule"]["site"]+1
    else:
        for key in ("binary", "binary75", "partial", "unrestricted"):
            result["graded_vs_"+key] = paired(rows, key, "graded")
        result["observations"] = {name: observation_budget(rows, name) for name in MENUS}
    result["minimax_ns"] = [losses(p, graded) for p in info["profiles"]]
    result["peak"] = []
    result["greedy_ns"] = []
    for profile in info["profiles"]:
        reports = ([profile["menus"][name] for name in ("binary", "partial", "bfloat", "all")]
                   if graded else [profile["lookahead"]])
        result["peak"].append([max(map(int, data["peak"])) for data in reports])
        result["greedy_ns"].append([data["greedy"]["greedy_gap_ns"] for data in reports])
    return result


def read_control(folder, name, prior):
    info = json.loads((folder/f"{name}.json").read_bytes())
    profile = info["profile"]
    assert info["model"] == name and profile["seed"] == 407
    assert info["train"] == prior["train"] and info["weights"] == prior["weights"]
    assert info["preprocess"] == prior["preprocess"]
    assert info["repeats"] == 3 and len(info["test"]) == 100
    assert set(Counter(item[1] for item in info["test"]).values()) == {10}
    assert len({item[0] for item in info["test"]}) == 100
    assert info["levels"] == [[sorted(column)[i] for i in (49, 74, 89)]
                              for column in zip(*info["observations"], strict=True)]
    assert len(info["observations"]) == 100
    assert profile["options"] == prior["profiles"][0]["options"]
    n = len(profile["costs"])
    assert len(info["levels"]) == n == len(prior["levels"])
    solution = optimal(profile)
    optimum = solution((None,)*(n-1)+(0,), n)
    assert optimum == info["optimum"] == charges(profile, info["static"])
    assert charges(profile, info["fp32"]) == solution((0,)*n, n)
    table = compile_bands(make_game(profile))[0]["graded"]
    assert canonical(table) == info["live"]
    all_prefixes(profile, MENUS["graded"], table)
    methods = ["fp32", "static", "live", "eager", "replay"]
    rng = random.Random(4713)
    records = []
    with gzip.open(folder/f"{name}.jsonl.gz", "rt") as source:
        for record, test in zip(source, info["test"], strict=True):
            image, label, route, bins, top, rounds = json.loads(record)
            assert test[:2] == [image, label] and len(rounds) == 3
            for times in rounds:
                rng.shuffle(methods)
                assert list(times) == methods and min(times.values()) > 0
            assert top["eager"] == top["live"] == top["replay"]
            assert all(0 <= v < 1000 for v in top.values())
            assert len(route) == len(bins) == n
            state, probes = 0, []
            for i, cell in enumerate(bins):
                assert cell in range(4)
                ask, choices = table[state]
                if ask:
                    probes.append(i)
                k, state = choices[cell]
                assert route[i] == k
            assert state is None
            row = {}
            for key in methods:
                path = info[key] if key in ("fp32", "static") else route
                word = tuple(profile["options"][k][0] for k in path)
                assert word[-1] == 0 and (key != "fp32" or not any(word))
                price = charges(profile, path)
                assert price == solution(word, n) >= optimum
                row[key] = dict(time=median(r[key] for r in rounds), top=top[key],
                                correct=int(top[key] == label), word=word,
                                price=price, probes=len(probes))
            assert row["live"]["price"] <= row["fp32"]["price"]
            records.append(row)
    result = dict(eligible=(n-1)*len(records),
                  live_calls=sum(row["live"]["probes"] for row in records))
    for key in ("live", "eager", "replay", "static", "fp32"):
        result[key] = dict(ms=round(median(r[key]["time"] for r in records)/1e6, 4),
                           correct=sum(r[key]["correct"] for r in records),
                           changes=sum(r[key]["top"] != r["fp32"]["top"] for r in records),
                           price_ns=median(r[key]["price"] for r in records),
                           modes=[sum(r[key]["word"].count(j) for r in records) for j in range(4)])
    for base, alt in (("eager", "live"), ("live", "replay"), ("fp32", "live"),
                      ("fp32", "static"), ("live", "static")):
        ratios = [r[base]["time"]/r[alt]["time"] for r in records]
        lo, _, hi = quantiles(ratios, method="inclusive")
        result[base+"_over_"+alt] = dict(ratio=round(median(ratios), 5),
                                          iqr=[round(lo, 5), round(hi, 5)],
                                          faster=sum(v > 1 for v in ratios))
    return result, info["test"]


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for the audit")
    check_small_example()
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else TRANSFER
    output, seen, prior = {}, set(), {}
    comparisons = {}
    for trial in ("binary", "bands"):
        folder = root/trial
        if not folder.exists() and len(sys.argv) > 1:
            continue
        graded = trial == "bands"
        results = {}
        files = None
        for model in NETWORKS:
            info, rows = read_run(folder, model, graded, "--smoke" in sys.argv)
            if graded:
                comparisons[model] = compare_menus(info, rows)
                print("Menu comparison", model, json.dumps(comparisons[model]), flush=True)
            prior[model] = info
            results[model] = summarize(info, rows, graded)
            if files is None:
                files = info["test"]
            assert info["test"] == files
            key = "graded" if graded else "compiled"
            print(trial, model, results[model]["peak"], results[model][key], flush=True)
        output[trial] = results
        assert not seen.intersection(x[0] for x in files)
        seen.update(x[0] for x in files)
    if (root/"control").exists() or len(sys.argv) == 1:
        output["control"] = {}
        files = None
        for model in NETWORKS:
            result, names = read_control(root/"control", model, prior[model])
            assert not seen.intersection(x[0] for x in names)
            if files is None:
                files = names
            assert files == names
            output["control"][model] = result
            print("control", model, result["live_calls"], result["eager_over_live"])
    assert output
    if comparisons:
        if "--save" in sys.argv:
            Path("replay.json").write_text(json.dumps(comparisons, indent=2, sort_keys=True)+"\n")
        else:
            assert comparisons == json.loads((root/"bands"/"replay.json").read_bytes())
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(output, indent=2, sort_keys=True)+"\n")
    else:
        assert output == json.loads((root/"summary.json").read_bytes())


if __name__ == "__main__":
    main()
