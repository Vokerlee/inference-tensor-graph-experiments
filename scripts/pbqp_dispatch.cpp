#include "pbqp_dispatch.hpp"

int main()
{
    omp_set_dynamic(0);
    const Source model(std::cin);
    auto g = model.fold();
    g.project();
    const Index index(g);
    const auto truth = solve(g, index, 1);
    std::vector<std::string> jobs = {"cpu1", "cpu4", "unary", "star", "hybrid"};
    std::mt19937 rng(70423);
    for (int round = -2; round < 31; round++) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (const auto& job : jobs) {
            const auto start = Clock::now();
            if (job.starts_with("cpu")) {
                const auto solutions = solve(g, index, job.back() - '0');
                const auto ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                        .count();
                if (solutions != truth)
                    throw std::logic_error("wrong CPU optimum");
                std::cout << round << ' ' << job << ' ' << ns << " 0 0 0 0 0\n";
            } else {
                Work work(g, index, job != "unary", job == "hybrid" ? 128 : 1, 1024);
                const auto ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                        .count();
                if (round == -2)
                    work.host_check(truth);
                const auto upload =
                    work.words.size() * sizeof(Cost) + work.tiles.size() * sizeof(boxes::Tile);
                const auto download = work.tiles.size() * sizeof(boxes::Minimum);
                std::cout << round << ' ' << job << ' ' << ns << ' ' << work.remote << ' '
                          << work.states << ' ' << work.tiles.size() << ' ' << upload << ' '
                          << download << '\n';
            }
        }
    }
}
