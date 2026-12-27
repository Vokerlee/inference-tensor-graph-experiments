#include "pbqp_suffix.hpp"
#include <random>

using namespace grouped;

int main(int argc, char** argv)
{
    if (argc != 2)
        throw std::invalid_argument("specify timing rounds");
    const auto rounds = std::stoi(argv[1]);
    omp_set_dynamic(0);
    Problem q(std::cin);
    std::mt19937 rng(307);
    Curve reference;
    std::array<int, 2> jobs{1, 4};
    auto ns = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
    };
    for (int repeat = -1; repeat < rounds; ++repeat) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (auto threads : jobs) {
            auto start = Clock::now();
            Instance g(q);
            if (reference.empty()) {
                for (const auto& group : g.groups)
                    std::cerr << "survivors " << group.options.size() << "\n";
            }
            auto built = Clock::now();
            Suffix solver(g);
            auto indexed = Clock::now();
            std::uint64_t probes = 0;
            auto answers = solver.solve(threads, probes);
            auto done = Clock::now();
            if (reference.empty()) {
                reference = answers;
                for (const auto& group : g.groups)
                    std::cout << "group " << group.weight << " " << group.width << " "
                              << group.original << " " << group.unconditional << " "
                              << group.options.size() << "\n";
                for (unsigned b = 0; b < g.budgets; ++b) {
                    const auto& row = answers[b];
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
            } else {
                for (unsigned b = 0; b < g.budgets; ++b)
                    if (reference[b].value != answers[b].value ||
                        reference[b].choice != answers[b].choice)
                        throw std::logic_error("worker count changes answer");
            }
            if (repeat >= 0)
                std::cout << "run " << repeat << " " << threads << " " << probes << " "
                          << ns(start, built) << " " << ns(built, indexed) << " "
                          << ns(indexed, done) << "\n";
        }
    }
}
