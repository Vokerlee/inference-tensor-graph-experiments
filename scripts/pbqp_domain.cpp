#include "pbqp_domain.hpp"
#include "pbqp_enumerate.hpp"
#include <optional>

// The volume is an output index. Visit each surviving tuple only once
// and merge private best tables, including the original tie rule.
Frontier direct(const Domain& domain, const Costs& g, int threads, int& team)
{
    std::array<Frontier, 4> partial;
    const auto& masks = domain.masks;
    std::array<std::vector<unsigned>, Groups> weights;
    for (unsigned i = 0; i < Groups; ++i)
        for (auto mask : masks[i])
            weights[i].push_back(Weight[i] * std::popcount(mask));
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
        team = omp_get_num_threads();
        auto& table = partial[omp_get_thread_num()];
#pragma omp for schedule(static) collapse(2)
        for (unsigned a = 0; a < masks[0].size(); ++a)
            for (unsigned b = 0; b < masks[1].size(); ++b) {
                const auto base = g.unary[0][a] + g.unary[1][b] + g.edges[0][1].at(a, b);
                const auto offset = weights[0][a] + weights[1][b];
                std::array<Cost, 1u << Width[3]> add{};
                for (unsigned d = 0; d < masks[3].size(); ++d)
                    add[d] = g.unary[3][d] + g.edges[0][3].at(a, d) + g.edges[1][3].at(b, d);
                for (unsigned c = 0; c < masks[2].size(); ++c) {
                    auto abc =
                        base + g.unary[2][c] + g.edges[0][2].at(a, c) + g.edges[1][2].at(b, c);
                    auto pos = offset + weights[2][c];
                    for (unsigned d = 0; d < masks[3].size(); ++d)
                        table[pos + weights[3][d]].offer(abc + add[d] + g.edges[2][3].at(c, d),
                            {a, b, c, d});
                }
            }
    }
    Frontier result;
    for (int i = 0; i < team; ++i)
        for (unsigned b = 0; b < Buckets; ++b)
            result[b].offer(partial[i][b].cost, partial[i][b].plan);
    return result;
}

enum class Mode {
    Full,
    Screened,
    Exchange,
    Conditional,
    ReducedScan,
    Direct,
    DirectConditional,
    FilteredLocal,
};

int main()
{
    omp_set_dynamic(0);
    Source source(std::cin);
    auto reference = enumerate(source.fold());
    for (bool condition : {false, true}) {
        if (Domain(source, condition, true).masks != Domain(source, condition).masks)
            throw std::logic_error("implication closure changes surviving masks");
    }
    for (unsigned b = 0; b < Buckets; ++b) {
        std::cout << "budget " << b;
        print(reference[b]);
        std::cout << '\n';
    }
    std::vector<std::pair<Mode, int>> jobs;
    for (auto mode : {Mode::Full, Mode::Screened, Mode::Exchange, Mode::Conditional,
             Mode::ReducedScan, Mode::Direct, Mode::DirectConditional, Mode::FilteredLocal})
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
                domain.emplace(source, mode != Mode::Exchange && mode != Mode::Direct,
                    mode >= Mode::Direct);
            auto selected = Clock::now();
            auto g = domain ? domain->fold(source) : source.fold();
            auto folded = Clock::now();
            int team = 0;
            auto indexed = folded;
            if (mode == Mode::Direct || mode == Mode::DirectConditional) {
                result = direct(*domain, g, threads, team);
            } else {
                g.project();
                Index index(g, domain ? &domain->masks : nullptr);
                Solver solver{g, index};
                indexed = Clock::now();
#pragma omp parallel num_threads(threads)
                {
#pragma omp single
                    team = omp_get_num_threads();
#pragma omp for schedule(dynamic, 1)
                    for (unsigned b = 0; b < Buckets; b++) {
                        if (mode == Mode::Screened || mode == Mode::FilteredLocal) {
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
            }
            if (domain)
                domain->restore(result);
            auto done = Clock::now();
            if (team != threads ||
                (mode != Mode::Screened && mode != Mode::FilteredLocal && result != reference))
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
