#include "pbqp_domain.hpp"
#include "pbqp_enumerate.hpp"
#include <optional>

enum class Mode {
    Full,
    Screened,
    Exchange,
    Conditional,
    ReducedScan,
};

int main()
{
    omp_set_dynamic(0);
    Source source(std::cin);
    auto reference = enumerate(source.fold());
    for (unsigned b = 0; b < Buckets; ++b) {
        std::cout << "budget " << b;
        print(reference[b]);
        std::cout << '\n';
    }
    std::vector<std::pair<Mode, int>> jobs;
    for (auto mode :
        {Mode::Full, Mode::Screened, Mode::Exchange, Mode::Conditional, Mode::ReducedScan})
        for (int threads : {1, 4})
            jobs.emplace_back(mode, threads);
    std::mt19937 rng(3087);
    for (int round = -1; round < 31; ++round) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (auto [mode, threads] : jobs) {
            Frontier result;
            std::array<Stats, Buckets> stats{};
            auto start = Clock::now();
            std::optional<Domain> domain;
            if (mode >= Mode::Exchange)
                domain.emplace(source, mode != Mode::Exchange);
            auto selected = Clock::now();
            auto g = domain ? domain->fold(source) : source.fold();
            auto folded = Clock::now();
            g.project();
            Index index(g, domain ? &domain->masks : nullptr);
            Solver solver{g, index};
            auto indexed = Clock::now();
            int team = 0;
#pragma omp parallel num_threads(threads)
            {
#pragma omp single
                team = omp_get_num_threads();
#pragma omp for schedule(dynamic, 1)
                for (unsigned b = 0; b < Buckets; b++) {
                    if (mode == Mode::Screened) {
                        auto& best = result[b];
                        for (const auto& h : index.lists[b]) {
                            if (h.lower > best.cost)
                                break;
                            auto current = solver.local(h);
                            ++stats[b].groups;
                            best.offer(current.cost, current.plan);
                        }
                    } else {
                        Entry seed;
                        result[b] = solver.run(b, stats[b], seed, mode != Mode::ReducedScan);
                    }
                }
            }
            if (domain)
                domain->restore(result);
            auto done = Clock::now();
            if (team != threads || (mode != Mode::Screened && result != reference))
                throw std::logic_error("wrong team or minimum");
            if (round == -1 && threads == 1) {
                unsigned misses = 0;
                Stats total{};
                for (unsigned b = 0; b < Buckets; ++b) {
                    misses += result[b].cost != reference[b].cost;
                    total.groups += stats[b].groups;
                    total.probes += stats[b].probes;
                    total.leaves += stats[b].leaves;
                }
                std::cout << "counts " << int(mode) << ' ' << misses << ' ' << total.groups << ' '
                          << total.probes << ' ' << total.leaves << ' '
                          << (domain ? domain->tests : 0);
                for (unsigned i = 0; i < Groups; ++i)
                    std::cout << ' ' << g.unary[i].size();
                std::cout << '\n';
            }
            if (round >= 0)
                std::cout << "run " << round << ' ' << int(mode) << ' ' << team << ' '
                          << elapsed(start, selected) << ' ' << elapsed(selected, folded) << ' '
                          << elapsed(folded, indexed) << ' ' << elapsed(indexed, done) << '\n';
        }
    }
}
