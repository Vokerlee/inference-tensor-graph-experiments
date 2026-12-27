#include "pbqp_frontier.hpp"

// Independent identity check. Visit each of the 2^Sites bit patterns once.
// No cost shifts, histogram sorting, descending updates or cutoffs.
Frontier enumerate(const Costs& g)
{
    std::array<Frontier, 4> partial;
#pragma omp parallel for schedule(static) num_threads(4)
    for (unsigned a = 0; a < (1u << Width[0]); a++) {
        auto& table = partial[omp_get_thread_num()];
        const auto ua = g.unary[0][a];
        const auto ba = Weight[0] * std::popcount(a);
        for (unsigned b = 0; b < (1u << Width[1]); b++) {
            const auto uab = ua + g.unary[1][b] + g.edges[0][1].at(a, b);
            const auto bab = ba + Weight[1] * std::popcount(b);
            std::array<Cost, (1u << Width[3])> add{};
            for (unsigned d = 0; d < (1u << Width[3]); d++)
                add[d] = g.unary[3][d] + g.edges[0][3].at(a, d) + g.edges[1][3].at(b, d);
            for (unsigned c = 0; c < (1u << Width[2]); c++) {
                const auto base =
                    uab + g.unary[2][c] + g.edges[0][2].at(a, c) + g.edges[1][2].at(b, c);
                const auto index = bab + Weight[2] * std::popcount(c);
                for (unsigned d = 0; d < (1u << Width[3]); d++)
                    table[index + Weight[3] * std::popcount(d)].offer(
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

int main(int argc, char** argv)
{
    const bool solveOnly = argc == 2 && std::string(argv[1]) == "--verify-only";
    if (argc > 1 && !solveOnly)
        return 2;
    omp_set_dynamic(0);
    Source source(std::cin);
    auto raw = source.fold();
    auto begin = Clock::now();
    const auto exact = enumerate(raw);
    std::cout << "reference " << elapsed(begin, Clock::now()) << '\n';
    if (solveOnly) {
        auto shifted = raw;
        shifted.project();
        Index index(shifted);
        Solver solver{shifted, index};
        for (unsigned b = 0; b < Buckets; b++) {
            Stats stats;
            Entry seed;
            const auto optimum = solver.run(b, stats, seed, false);
            if (optimum != exact[b])
                throw std::logic_error("wrong shared frontier");
            std::cout << b;
            print(optimum);
            std::cout << ' ' << stats.groups << ' ' << stats.probes << '\n';
        }
        return 0;
    }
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
