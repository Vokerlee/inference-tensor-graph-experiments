#pragma once

// A0 is the high-precision reference option. Option numbers count
// equal-sized precision steps saved per activation. The input stream
// holds an upper-triangular table of nonzero-option coefficients.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace grouped {

using Cost = std::int64_t;
using Clock = std::chrono::steady_clock;
constexpr unsigned MaxGroups = 6;
constexpr unsigned MaxWidth = 9;
constexpr unsigned MaxSites = MaxGroups * MaxWidth;
constexpr unsigned MaxLevels = 3;

struct Site {
    unsigned weight;
    std::array<Cost, MaxLevels> unary{};
    std::array<std::array<std::array<Cost, MaxLevels>, MaxLevels>, MaxSites> pair{};
};

struct Problem {
    unsigned n, levels, budgets = 1;
    std::vector<Site> sites;

    explicit Problem(std::istream& input)
    {
        if (!(input >> n >> levels) || n == 0 || n > MaxSites || levels < 2 || levels > MaxLevels)
            throw std::invalid_argument("invalid model size");
        sites.resize(n);
        unsigned previous = 0;
        for (auto& site : sites) {
            if (!(input >> site.weight) || !site.weight || site.weight < previous ||
                site.weight > 256)
                throw std::invalid_argument("bad per-site activation volume");
            budgets += (levels - 1) * site.weight;
            previous = site.weight;
        }
        for (unsigned i = 0; i < n; ++i)
            for (unsigned a = 1; a < levels; ++a)
                for (unsigned j = i; j < n; ++j)
                    for (unsigned b = (i == j ? a : 1); b < levels; ++b) {
                        Cost cost;
                        if (!(input >> cost) || cost < -1000000000000LL || cost > 1000000000000LL)
                            throw std::invalid_argument("missing or oversized coefficient");
                        if (i == j) {
                            if (a == b)
                                sites[i].unary[a] = cost;
                            else if (cost != 0)
                                throw std::invalid_argument("mutually exclusive options");
                        } else {
                            sites[i].pair[j][a][b] = cost;
                            sites[j].pair[i][b][a] = cost;
                        }
                    }
    }
};

struct Option {
    unsigned code = 0;
    unsigned budget = 0;
    Cost unary = 0;
    std::array<unsigned, MaxWidth> bits{};
};

struct Exchange {
    Cost exterior;
    std::array<std::array<Cost, MaxLevels>, MaxWidth> delta{};

    bool dominates(const Option& option) const
    {
        Cost upper = exterior;
        for (unsigned k = 0; k < MaxWidth; ++k)
            upper += delta[k][option.bits[k]];
        return upper < 0;
    }
};

// Preserve volume by changing two sites. With three levels this
// includes 8+4 <-> 6+6 in addition to permutations.
struct Group {
    unsigned first, width, weight;
    std::vector<Option> options;
    unsigned unconditional = 0;
    unsigned original = 0;

    Group(const Problem& q, unsigned first, unsigned width)
        : first(first)
        , width(width)
        , weight(q.sites[first].weight)
    {
        if (width > MaxWidth)
            throw std::invalid_argument("group too large");
        using Key = std::array<unsigned, 4>;
        using Table =
            std::array<std::array<std::array<std::array<unsigned, MaxLevels>, MaxLevels>, MaxWidth>,
                MaxWidth>;
        Table forbidden{};
        std::vector<std::pair<Key, Exchange>> conditional;
        for (unsigned i = 0; i < width; ++i)
            for (unsigned j = i + 1; j < width; ++j)
                for (unsigned a = 0; a < q.levels; ++a)
                    for (unsigned b = 0; b < q.levels; ++b)
                        for (unsigned c = 0; c < q.levels; ++c) {
                            if (a == c || c > a + b || a + b - c >= q.levels)
                                continue;
                            const unsigned d = a + b - c;
                            const auto& left = q.sites[first + i];
                            const auto& right = q.sites[first + j];
                            const auto& link = left.pair[first + j];
                            const auto fixed = left.unary[c] - left.unary[a] + right.unary[d] -
                                right.unary[b] + link[c][d] - link[a][b];
                            Exchange rule{fixed};
                            Cost worst = fixed;
                            for (unsigned t = 0; t < q.n; ++t) {
                                if (t == first + i || t == first + j)
                                    continue;
                                Cost hi = 0;
                                for (unsigned e = 1; e < q.levels; ++e) {
                                    const Cost v = left.pair[t][c][e] - left.pair[t][a][e] +
                                        right.pair[t][d][e] - right.pair[t][b][e];
                                    hi = std::max(hi, v);
                                    if (t >= first && t < first + width)
                                        rule.delta[t - first][e] = v;
                                }
                                if (t < first || t >= first + width)
                                    rule.exterior += hi;
                                worst += hi;
                            }
                            if (worst < 0)
                                forbidden[i][j][a][b] = 1;
                            else
                                conditional.emplace_back(Key{i, j, a, b}, rule);
                        }
        // Every unconditional implication acts on a prefix. A rejected
        // prefix need not be expanded, even at three choices per site.
        original = 1;
        for (unsigned k = 0; k < width; ++k)
            original *= q.levels;
        auto visit = [&](auto& recurse, Option prefix, unsigned k) -> void {
            if (k == width) {
                ++unconditional;
                for (const auto& test : conditional) {
                    const auto [i, j, a, b] = test.first;
                    if (prefix.bits[i] == a && prefix.bits[j] == b && test.second.dominates(prefix))
                        return;
                }
                options.push_back(prefix);
                return;
            }
            if (k >= MaxWidth)
                throw std::logic_error("prefix width overflow");
            for (unsigned a = 0; a < q.levels; ++a) {
                Option next = prefix;
                next.bits[k] = a;
                next.code = q.levels * prefix.code + a;
                next.budget += a * weight;
                next.unary += q.sites[first + k].unary[a];
                bool valid = true;
                for (unsigned j = 0; j < k; ++j) {
                    if (forbidden[j][k][prefix.bits[j]][a]) {
                        valid = false;
                        break;
                    }
                    next.unary += q.sites[first + k].pair[first + j][a][prefix.bits[j]];
                }
                if (valid)
                    recurse(recurse, next, k + 1);
            }
        };
        visit(visit, Option{}, 0);
        std::vector<bool> reachable((q.levels - 1) * width + 1);
        for (const auto& option : options)
            reachable[option.budget / weight] = true;
        if (std::find(reachable.begin(), reachable.end(), false) != reachable.end())
            throw std::logic_error("filter discarded an entire local budget");
    }
};

struct Table {
    unsigned cols;
    std::vector<Cost> data;

    Cost at(unsigned row, unsigned col) const { return data[row * cols + col]; }

    void form(const Problem& q, const Group& u, const Group& v)
    {
        cols = v.options.size();
        data.reserve(cols * u.options.size());
        for (const auto& a : u.options) {
            std::array<std::array<Cost, MaxLevels>, MaxWidth> partial{};
            for (unsigned j = 0; j < v.width; ++j)
                for (unsigned i = 0; i < u.width; ++i)
                    for (unsigned b = 1; b < q.levels; ++b)
                        partial[j][b] += q.sites[u.first + i].pair[v.first + j][a.bits[i]][b];
            for (const auto& b : v.options) {
                Cost value = 0;
                for (unsigned j = 0; j < v.width; ++j)
                    value += partial[j][b.bits[j]];
                data.push_back(value);
            }
        }
    }
};

using Plan = std::array<unsigned, MaxGroups>;
constexpr Cost Inf = std::numeric_limits<Cost>::max() / 4;

struct Entry {
    Cost value = Inf;
    Plan choice{};

    void offer(Cost score, const Plan& p)
    {
        if (score < value || (score == value && p < choice)) {
            value = score;
            choice = p;
        }
    }
};

using Curve = std::vector<Entry>;

struct Instance {
    std::vector<Group> groups;
    std::array<std::array<Table, MaxGroups>, MaxGroups> edges;
    unsigned budgets;

    // Allocate just the domains when constructing a smaller relaxation.
    explicit Instance(unsigned budgets, const std::vector<Group>& domains)
        : groups(domains)
        , budgets(budgets)
    {
        if (groups.size() < 2 || groups.size() > MaxGroups)
            throw std::invalid_argument("unsupported number of groups");
    }

    explicit Instance(const Problem& q)
        : budgets(q.budgets)
    {
        unsigned i = 0;
        while (i < q.n) {
            unsigned j = i + 1;
            while (j < q.n && q.sites[j].weight == q.sites[i].weight)
                ++j;
            groups.emplace_back(q, i, j - i);
            i = j;
        }
        if (groups.size() < 2 || groups.size() > MaxGroups)
            throw std::invalid_argument("unsupported number of groups");
        std::uint64_t entries = 0;
        for (unsigned a = 0; a < groups.size(); ++a)
            for (unsigned b = a + 1; b < groups.size(); ++b)
                entries += groups[a].options.size() * groups[b].options.size();
        if (entries > 8000000)
            throw std::length_error("table memory budget exhausted");
        for (unsigned a = 0; a < groups.size(); ++a)
            for (unsigned b = a + 1; b < groups.size(); ++b)
                edges[a][b].form(q, groups[a], groups[b]);
    }
};

} // namespace grouped
