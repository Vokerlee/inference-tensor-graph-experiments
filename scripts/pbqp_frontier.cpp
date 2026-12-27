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
constexpr unsigned Buckets = 382;
constexpr unsigned Sites = 30;
constexpr Plan Width{9, 9, 9, 3};
constexpr Plan Weight{1, 4, 16, 64};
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
                const unsigned k = 9 * i + std::countr_zero(a);
                const auto prev = a & (a - 1);
                auto v = g.unary[i][prev] + sums[k][k];
                for (auto rest = prev; rest; rest &= rest - 1)
                    v += sums[k][9 * i + std::countr_zero(rest)];
                g.unary[i][a] = v;
            }
            for (unsigned j = i + 1; j < Groups; j++) {
                const unsigned nj = 1u << Width[j];
                auto& e = g.edges[i][j];
                e.cols = nj;
                e.table.resize(ni * nj);
                for (unsigned a = 1; a < ni; a++) {
                    const unsigned k = 9 * i + std::countr_zero(a);
                    auto* row = e.table.data() + a * nj;
                    const auto prev = a & (a - 1);
                    const auto* base = e.table.data() + prev * nj;
                    for (unsigned b = 1; b < nj; b++)
                        row[b] = prev ? base[b] + e.at(a ^ prev, b)
                                      : row[b & (b - 1)] + sums[k][9 * j + std::countr_zero(b)];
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

    explicit Index(const Costs& g)
    {
        for (unsigned i = 0; i < Groups; i++) {
            const auto& u = g.unary[i];
            for (unsigned a = 0; a < u.size(); a++)
                order[i][std::popcount(a)].push_back(a);
            for (auto& options : order[i])
                std::stable_sort(options.begin(), options.end(),
                    [&](auto a, auto b) { return u[a] < u[b]; });
        }
        for (unsigned a = 0; a <= 9; a++)
            for (unsigned b = 0; b <= 9; b++)
                for (unsigned c = 0; c <= 9; c++)
                    for (unsigned d = 0; d <= 3; d++) {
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

// Independent identity check. Visit each of the 2^30 bit patterns once.
// No cost shifts, histogram sorting, descending updates or cutoffs.
Frontier enumerate(const Costs& g)
{
    std::array<Frontier, 4> partial;
#pragma omp parallel for schedule(static) num_threads(4)
    for (unsigned a = 0; a < 512; a++) {
        auto& table = partial[omp_get_thread_num()];
        const auto ua = g.unary[0][a];
        const auto ba = std::popcount(a);
        for (unsigned b = 0; b < 512; b++) {
            const auto uab = ua + g.unary[1][b] + g.edges[0][1].at(a, b);
            const auto bab = ba + 4 * std::popcount(b);
            std::array<Cost, 8> add{};
            for (unsigned d = 0; d < 8; d++)
                add[d] = g.unary[3][d] + g.edges[0][3].at(a, d) + g.edges[1][3].at(b, d);
            for (unsigned c = 0; c < 512; c++) {
                const auto base =
                    uab + g.unary[2][c] + g.edges[0][2].at(a, c) + g.edges[1][2].at(b, c);
                const auto index = bab + 16 * std::popcount(c);
                for (unsigned d = 0; d < 8; d++)
                    table[index + 64 * std::popcount(d)].offer(
                        base + add[d] + g.edges[2][3].at(c, d), {a, b, c, d}
                    );
            }
        }
    }
    Frontier out;
    for (const auto& part : partial)
        for (unsigned b = 0; b < Buckets; b++)
            out[b].offer(part[b].cost, part[b].plan);
    return out;
}

using Clock = std::chrono::steady_clock;

auto elapsed(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

void print(const Entry& e)
{
    std::cout << ' ' << e.cost;
    for (auto x : e.plan)
        std::cout << ' ' << x;
}

int main()
{
    omp_set_dynamic(0);
    Source source(std::cin);
    auto raw = source.fold();
    auto begin = Clock::now();
    const auto exact = enumerate(raw);
    std::cout << "reference " << elapsed(begin, Clock::now()) << '\n';
    std::mt19937 rng(9907);

    enum Mode {
        Separate,
        Shared,
        Descent,
        ScreenedDescent,
        Unrefined,
    };

    std::vector<std::pair<Mode, int>> jobs;
    for (auto mode : {Separate, Shared, Descent, ScreenedDescent, Unrefined})
        for (int threads : {1, 4})
            jobs.emplace_back(mode, threads);
    for (int round = -1; round < 31; round++) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (auto [mode, threads] : jobs) {
            Frontier result, seeds;
            std::array<Stats, Buckets> stats{};
            auto start = Clock::now();
            auto g = source.fold();
            auto folded = Clock::now();
            g.project();
            Index index(g);
            Solver solver{g, index};
            auto indexed = Clock::now();
            int team = 0;
#pragma omp parallel num_threads(threads)
            {
#pragma omp single
                team = omp_get_num_threads();
#pragma omp for schedule(dynamic, 1)
                for (unsigned b = 0; b < Buckets; b++) {
                    if (mode == Shared || mode == Unrefined) {
                        result[b] = solver.run(b, stats[b], seeds[b], mode == Shared);
                    } else {
                        Entry best;
                        for (const auto& h : index.lists[b]) {
                            if (mode == ScreenedDescent && h.lower > best.cost)
                                break;
                            auto current = solver.local(h);
                            ++stats[b].groups;
                            Plan p{};
                            if (mode == Separate)
                                solver.explore<0>(h, current, p, h.lower, stats[b]);
                            best.offer(current.cost, current.plan);
                        }
                        result[b] = best;
                    }
                }
            }
            auto done = Clock::now();
            if (team != threads || (mode != Descent && mode != ScreenedDescent && result != exact))
                throw std::logic_error("wrong team or minimum");
            if (round >= 0)
                std::cout << "run " << round << ' ' << mode << ' ' << team << ' '
                          << elapsed(start, folded) << ' ' << elapsed(folded, indexed) << ' '
                          << elapsed(indexed, done) << '\n';
            if (round == -1 && threads == 1)
                for (unsigned b = 0; b < Buckets; b++) {
                    std::cout << "bucket " << mode << ' ' << b << ' ' << stats[b].groups << ' '
                              << stats[b].probes << ' ' << stats[b].leaves;
                    print(result[b]);
                    if (mode == Shared)
                        print(seeds[b]);
                    std::cout << '\n';
                }
        }
    }
}
