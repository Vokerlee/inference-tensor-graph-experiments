// Time the same calibrated objective when a user requests only one budget.
#include "pbqp_profiles.hpp"

#include <random>

using namespace grouped;

namespace {

template<class Finish>
void query(const Suffix& solver, unsigned budget, Entry& answer, std::uint64_t& probes,
    const Finish& finish)
{
    Plan plan{};
    solver.visit(solver.g.groups.size() - 1, budget, 0, plan, answer, probes, finish);
}

void solve(const Problem& q, unsigned budget, int method, int round)
{
    auto start = Clock::now();
    Instance full(q);
    auto built = Clock::now();
    Entry answer;
    std::uint64_t probes = 0;
    Clock::time_point indexed;
    auto run = [&](const Suffix& solver, const auto& finish) {
        indexed = Clock::now();
        query(solver, budget, answer, probes, finish);
    };
    if (method == 0) {
        Suffix solver(full);
        run(solver, Suffix::Accept{});
    } else {
        Profiles reduced(full);
        Suffix solver(reduced.coarse);
        run(solver, reduced);
    }
    auto end = Clock::now();
    auto ns = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
    };
    if (answer.value == Inf)
        throw std::runtime_error("budget not reachable");
    if (round < 0)
        return;
    std::cout << "point " << budget << ' ' << round << ' ' << method << ' ' << ns(start, built)
              << ' ' << ns(built, indexed) << ' ' << ns(indexed, end) << ' ' << probes << ' '
              << answer.value;
    for (unsigned i = 0; i < full.groups.size(); ++i) {
        const auto& group = full.groups[i];
        const auto& selected = group.options[answer.choice[i]];
        for (unsigned j = 0; j < group.width; ++j)
            std::cout << ' ' << selected.bits[j];
    }
    std::cout << '\n';
}

} // namespace

int main()
{
    Problem q(std::cin);
    std::mt19937 rng(281);
    std::array<int, 6> jobs{0, 1, 2, 3, 4, 5};
    for (int r = -1; r < 21; ++r) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (int job : jobs)
            solve(q, (q.budgets - 1) * (1 + job / 2) / 4, job % 2, r);
    }

    // Give the external optimizer the same dominance-screened domains.
    Instance full(q);
    for (const auto& group : full.groups)
        for (const auto& option : group.options) {
            std::cout << "allow " << group.first;
            for (unsigned j = 0; j < group.width; ++j)
                std::cout << ' ' << option.bits[j];
            std::cout << '\n';
        }
}
