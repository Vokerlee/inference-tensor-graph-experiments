#include "pbqp_enumerate.hpp"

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
