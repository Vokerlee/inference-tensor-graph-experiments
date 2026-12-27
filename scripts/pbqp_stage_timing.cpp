// Time the same four-domain PBQP from already materialized unary and edge costs.
#include "pbqp_stage_instance.hpp"

struct Result {
    TriangleMinimum best;
    std::size_t rows = 0;
    int workers = 1;
};

Result solve(const TriangleSearch& search, std::size_t n, int workers)
{
    Result out;
    if (workers == 1) {
        out.best = search.solve(0, n, &out.rows);
        return out;
    }
#pragma omp parallel num_threads(workers)
    {
        const auto i = omp_get_thread_num();
        const auto count = omp_get_num_threads();
        std::size_t rows = 0;
        const auto local = search.solve(n * i / count, n * (i + 1) / count, &rows);
#pragma omp critical
        {
            if (local.key() < out.best.key())
                out.best = local;
            out.rows += rows;
            out.workers = count;
        }
    }
    return out;
}

int main()
{
    omp_set_dynamic(0);
    Instance graph(std::cin);
    const auto exact = graph.scan();
    Prepared cached(graph);
    TriangleSearch search(cached.tables());
    std::vector<std::string> methods = {"scan", "prepare1", "prepare2", "prepare4", "ready1",
        "ready2", "ready4"};
    std::mt19937 rng(3920);
    constexpr int batch = 8;
    for (int round = -3; round < 31; round++) {
        std::shuffle(methods.begin(), methods.end(), rng);
        for (auto& name : methods) {
            const auto start = Clock::now();
            Result result;
            for (int i = 0; i < batch; i++) {
                if (name == "scan")
                    result = {graph.scan(), cached.l.size(), 1};
                else if (name.starts_with("ready"))
                    result = solve(search, cached.p.size(), name.back() - '0');
                else {
                    Prepared plan(graph);
                    TriangleSearch fresh(plan.tables());
                    result = solve(fresh, plan.p.size(), name.back() - '0');
                }
                if (result.best.key() != exact.key())
                    throw std::logic_error("wrong assignment");
            }
            const auto end = Clock::now();
            const auto ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
            auto [cost, x, y, z] = result.best;
            std::cout << round << ' ' << name << ' ' << ns << ' ' << batch << ' ' << cost << ' '
                      << x / graph.k << ' ' << y << ' ' << z << ' ' << x % graph.k << ' '
                      << result.rows << ' ' << result.workers << '\n';
        }
    }
}
