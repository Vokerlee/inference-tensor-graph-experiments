#pragma once

// Exact PBQP frontiers for four resolution groups. Integer site effects
// are rounded before folding. Sum of absolute coefficients fits int64_t.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Cost = std::int64_t;
using Plan = std::array<unsigned, 4>;
constexpr unsigned Groups = 4;
#if defined(PBQP_CHANNEL_PAIRS)
constexpr Plan Width{8, 8, 8, 8};
constexpr Plan Weight{1, 1, 1, 1};
#else
constexpr Plan Width{9, 9, 9, 3};
constexpr Plan Weight{1, 4, 16, 64};
#endif
constexpr auto start_site(unsigned i)
{
    return std::accumulate(Width.begin(), Width.begin() + i, 0u);
}

constexpr unsigned Sites = start_site(Groups);
constexpr unsigned Buckets = 1 + std::inner_product(Width.begin(), Width.end(), Weight.begin(), 0u);
static_assert(*std::max_element(Width.begin(), Width.end()) <= 9);
constexpr Cost Infinity = std::numeric_limits<Cost>::max();

struct Entry {
    Cost cost = Infinity;
    Plan plan{};

    void offer(Cost value, const Plan& p)
    {
        if (value < cost || (value == cost && p < plan)) {
            cost = value;
            plan = p;
        }
    }

    bool operator==(const Entry&) const = default;
};

using Frontier = std::array<Entry, Buckets>;

struct Pair {
    unsigned cols = 0;
    std::vector<Cost> table;

    Cost& at(unsigned a, unsigned b) { return table[a * cols + b]; }

    Cost at(unsigned a, unsigned b) const { return table[a * cols + b]; }
};

struct Costs {
    std::array<std::vector<Cost>, Groups> unary;
    std::array<std::array<Pair, Groups>, Groups> edges;

    Cost value(const Plan& p) const
    {
        Cost total = 0;
        for (unsigned i = 0; i < Groups; i++) {
            total += unary[i][p[i]];
            for (unsigned j = i + 1; j < Groups; j++)
                total += edges[i][j].at(p[i], p[j]);
        }
        return total;
    }

    // Shift pair costs into their endpoints without changing any score.
    void project()
    {
        for (unsigned i = 0; i < Groups; i++)
            for (unsigned j = i + 1; j < Groups; j++) {
                auto& e = edges[i][j];
                std::vector<Cost> col(e.cols, Infinity);
                for (unsigned a = 0; a < unary[i].size(); a++) {
                    auto* row = e.table.data() + a * e.cols;
                    const auto m = *std::min_element(row, row + e.cols);
                    unary[i][a] += m;
                    for (unsigned b = 0; b < e.cols; b++) {
                        row[b] -= m;
                        col[b] = std::min(col[b], row[b]);
                    }
                }
                for (unsigned b = 0; b < e.cols; b++)
                    unary[j][b] += col[b];
                for (unsigned a = 0; a < unary[i].size(); a++)
                    for (unsigned b = 0; b < e.cols; b++)
                        e.at(a, b) -= col[b];
            }
    }
};

struct Source {
    std::array<std::array<Cost, Sites>, Sites> sums{};

    explicit Source(std::istream& f)
    {
        for (unsigned i = 0; i < Sites; i++)
            for (unsigned j = i; j < Sites; j++) {
                Cost v;
                if (!(f >> v) || v < -1000000000000LL || v > 1000000000000LL)
                    throw std::invalid_argument("site cost outside [-1,1] at scale 1e12");
                sums[i][j] = v;
            }
    }

    Costs fold() const
    {
        Costs g;
        for (unsigned i = 0; i < Groups; i++) {
            const unsigned ni = 1u << Width[i];
            g.unary[i].resize(ni);
            for (unsigned a = 1; a < ni; a++) {
                const unsigned k = start_site(i) + std::countr_zero(a);
                const auto prev = a & (a - 1);
                auto v = g.unary[i][prev] + sums[k][k];
                for (auto rest = prev; rest; rest &= rest - 1)
                    v += sums[k][start_site(i) + std::countr_zero(rest)];
                g.unary[i][a] = v;
            }
            for (unsigned j = i + 1; j < Groups; j++) {
                const unsigned nj = 1u << Width[j];
                auto& e = g.edges[i][j];
                e.cols = nj;
                e.table.resize(ni * nj);
                for (unsigned a = 1; a < ni; a++) {
                    const unsigned k = start_site(i) + std::countr_zero(a);
                    auto* row = e.table.data() + a * nj;
                    const auto prev = a & (a - 1);
                    const auto* base = e.table.data() + prev * nj;
                    for (unsigned b = 1; b < nj; b++)
                        row[b] = prev
                            ? base[b] + e.at(a ^ prev, b)
                            : row[b & (b - 1)] + sums[k][start_site(j) + std::countr_zero(b)];
                }
            }
        }
        return g;
    }
};

unsigned budget(const Plan& counts)
{
    return std::inner_product(counts.begin(), counts.end(), Weight.begin(), 0u);
}

struct Histogram {
    Cost lower = 0;
    Plan k{};
    Plan start{};
};

struct Index {
    std::array<std::array<std::vector<unsigned>, 10>, Groups> order;
    std::array<std::vector<Histogram>, Buckets> lists;

    explicit Index(const Costs& g, const std::array<std::vector<unsigned>, Groups>* masks = nullptr)
    {
        for (unsigned i = 0; i < Groups; i++) {
            const auto& u = g.unary[i];
            for (unsigned a = 0; a < u.size(); a++)
                order[i][std::popcount(masks ? (*masks)[i][a] : a)].push_back(a);
            for (auto& options : order[i])
                std::stable_sort(options.begin(), options.end(),
                    [&](auto a, auto b) { return u[a] < u[b]; });
        }
        for (unsigned a = 0; a <= Width[0]; a++)
            for (unsigned b = 0; b <= Width[1]; b++)
                for (unsigned c = 0; c <= Width[2]; c++)
                    for (unsigned d = 0; d <= Width[3]; d++) {
                        Histogram h;
                        h.k = {a, b, c, d};
                        for (unsigned i = 0; i < Groups; i++) {
                            h.start[i] = order[i][h.k[i]].front();
                            h.lower += g.unary[i][h.start[i]];
                        }
                        lists[budget(h.k)].push_back(h);
                    }
        for (auto& list : lists)
            std::stable_sort(list.begin(), list.end(),
                [](const auto& a, const auto& b) { return a.lower < b.lower; });
    }
};

struct Stats {
    std::uint64_t groups = 0, probes = 0, leaves = 0;
};

struct Solver {
    const Costs& g;
    const Index& index;
    static constexpr Plan Sequence{3, 0, 1, 2};

    // Each remaining unary has already paid its minimum for this histogram.
    // Every unvisited edge still has nonnegative cost.
    template<unsigned Depth>
    void explore(const Histogram& h, Entry& best, Plan& p, Cost partial, Stats& stats) const
    {
        constexpr unsigned i = Sequence[Depth];
        const auto minval = g.unary[i][h.start[i]];
        for (unsigned a : index.order[i][h.k[i]]) {
            ++stats.probes;
            Cost score = partial + g.unary[i][a] - minval;
            if (score > best.cost)
                break;
            p[i] = a;
            for (unsigned r = 0; r < Depth; r++) {
                const auto j = Sequence[r];
                score += j < i ? g.edges[j][i].at(p[j], a) : g.edges[i][j].at(a, p[j]);
            }
            if (score > best.cost)
                continue;
            if constexpr (Depth + 1 == Groups) {
                ++stats.leaves;
                best.offer(score, p);
            } else {
                explore<Depth + 1>(h, best, p, score, stats);
            }
        }
    }

    Cost incident(const Plan& p, unsigned i, unsigned a) const
    {
        Cost cost = g.unary[i][a];
        for (unsigned j = 0; j < i; j++)
            cost += g.edges[j][i].at(p[j], a);
        for (unsigned j = i + 1; j < Groups; j++)
            cost += g.edges[i][j].at(a, p[j]);
        return cost;
    }

    Entry local(const Histogram& h) const
    {
        Plan p = h.start;
        Cost best = g.value(p);
        for (;;) {
            const auto before = best;
            for (unsigned i = 0; i < Groups; i++) {
                const auto fixed = best - incident(p, i, p[i]);
                for (auto a : index.order[i][h.k[i]]) {
                    auto score = fixed + incident(p, i, a);
                    if (score < best) {
                        best = score;
                        p[i] = a;
                    }
                }
            }
            if (before == best)
                return {best, p};
        }
    }

    Entry run(unsigned b, Stats& stats, Entry& seed, bool refine = true) const
    {
        const auto& list = index.lists[b];
        if (list.empty())
            throw std::logic_error("unreachable budget");
        const auto& first = list.front();
        seed = refine ? local(first) : Entry{g.value(first.start), first.start};
        Entry best = seed;
        for (const auto& h : list) {
            if (h.lower > best.cost)
                break;
            ++stats.groups;
            Plan p{};
            explore<0>(h, best, p, h.lower, stats);
        }
        return best;
    }
};
