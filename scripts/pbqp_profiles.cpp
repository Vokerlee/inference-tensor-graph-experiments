#include "pbqp_profiles.hpp"
#include <random>

using namespace grouped;

namespace {
auto ns(auto a, auto b)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

Curve timed(const Problem& q, int round, int method, int team)
{
    std::uint64_t probes = 0;
    auto start = Clock::now();
    Instance full(q);
    auto built = Clock::now();
    auto report = [&](auto& solver, const auto& finish) {
        auto ready = Clock::now();
        auto curve = solver.solve(team, probes, finish);
        auto end = Clock::now();
        if (round >= 0)
            std::cout << "run " << round << " " << method << " " << team << " " << probes << " "
                      << ns(start, built) << " " << ns(built, ready) << " " << ns(ready, end)
                      << "\n";
        return curve;
    };
    if (method == 0) {
        Suffix solver(full);
        return report(solver, Suffix::Accept { });
    }
    Profiles reduced(full);
    Suffix solver(reduced.coarse);
    return report(solver, reduced);
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
        throw std::invalid_argument("specify timing rounds");
    const auto rounds = std::stoi(argv[1]);
    omp_set_dynamic(0);
    Problem q(std::cin);
    std::mt19937 rng(1701);
    Curve reference;
    std::array<int, 4> jobs { 0, 1, 2, 3 };
    for (int repeat = -1; repeat < rounds; ++repeat) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (auto id : jobs) {
            auto result = timed(q, repeat, id / 2, id % 2 ? 4 : 1);
            if (reference.empty())
                reference = result;
            for (unsigned b = 0; b < q.budgets; ++b)
                if (reference[b].value != result[b].value
                    || reference[b].choice != result[b].choice)
                    throw std::logic_error("method or team changed assignment");
        }
    }
    Instance g(q);
    for (unsigned b = 0; b < q.budgets; ++b) {
        const auto& row = reference[b];
        if (row.value == Inf)
            continue;
        std::cout << "point " << b << " " << row.value;
        for (unsigned i = 0; i < g.groups.size(); ++i) {
            auto& group = g.groups[i];
            for (unsigned j = 0; j < group.width; ++j)
                std::cout << " " << group.options[row.choice[i]].bits[j];
        }
        std::cout << "\n";
    }
}
