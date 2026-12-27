// Profile the complete integer solve, starting from the same PBQP arrays.
#include "pbqp_stage_instance.hpp"

struct Solution {
    TriangleMinimum best;
    std::size_t rows = 0;
    int workers = 1;
};

// Reparameterize the b-c edge. Move the column minimum into c, then
// the residual row minimum into b. Equality leaves a nonnegative residual.
struct Potentials {
    Table v, w;

    explicit Potentials(const Instance& g, bool project)
        : v(g.n)
        , w(g.n)
    {
        const auto n = g.n;
        if (project) {
            std::copy_n(g.bc.begin(), n, w.begin());
            for (std::size_t b = 1; b < n; b++)
                for (std::size_t c = 0; c < n; c++)
                    w[c] = std::min(w[c], g.bc[b * n + c]);
        }
        for (std::size_t b = 0; b < n; b++) {
            Cost t = std::numeric_limits<Cost>::max();
            for (std::size_t c = 0; c < n; c++)
                t = std::min(t, g.bc[b * n + c] - w[c]);
            v[b] = t;
        }
    }

    Solution range(const Instance& g, std::size_t start, std::size_t stride) const
    {
        Solution out;
        const auto n = g.n;
        Table right(n);
        for (std::size_t d = 0; d < g.k; d++) {
            Table bcost(n), ccost(n);
            for (std::size_t i = 0; i < n; i++) {
                bcost[i] = g.unary[1][i] + g.bd[i * g.k + d];
                ccost[i] = g.unary[2][i] + g.cd[i * g.k + d];
            }
            for (std::size_t a = start; a < n; a += stride) {
                const auto p = g.prefix(a, d);
                Cost lower = std::numeric_limits<Cost>::max();
                for (std::size_t c = 0; c < n; c++) {
                    right[c] = g.ac[a * n + c] + ccost[c];
                    lower = std::min(lower, right[c] + w[c]);
                }
                for (std::size_t b = 0; b < n; b++) {
                    const auto base = p + g.ab[a * n + b] + bcost[b];
                    // Loop order differs from tie order. Equality must survive.
                    if (base + v[b] + lower > out.best.cost)
                        continue;
                    ++out.rows;
                    const auto* row = g.bc.data() + b * n;
                    Cost value = std::numeric_limits<Cost>::max();
                    for (std::size_t c = 0; c < n; c++)
                        value = std::min(value, right[c] + row[c]);
                    if (base + value <= out.best.cost) {
                        std::size_t c = 0;
                        while (value != right[c] + row[c])
                            ++c;
                        TriangleMinimum candidate{base + value, a * g.k + d, b, c};
                        if (candidate.key() < out.best.key())
                            out.best = candidate;
                    }
                }
            }
        }
        return out;
    }
};

enum class Method {
    Scan,
    Row,
    Project,
};

template<class F>
Solution workers(int threads, F run)
{
    if (threads == 1)
        return run(0, 1);
    Solution result;
#pragma omp parallel num_threads(threads)
    {
        const auto count = omp_get_num_threads();
        const auto local = run(omp_get_thread_num(), count);
#pragma omp critical
        {
            if (local.best.key() < result.best.key())
                result.best = local.best;
            result.rows += local.rows;
            result.workers = count;
        }
    }
    return result;
}

Solution execute(const Instance& g, Method method, int threads)
{
    if (method == Method::Scan)
        return workers(threads, [&](std::size_t i, std::size_t step) {
            const auto part = (g.n + step - 1 - i) / step;
            return Solution{g.scan(i, step), part * g.n * g.k, 1};
        });
    const Potentials p(g, method == Method::Project);
    return workers(threads, [&](std::size_t i, std::size_t step) { return p.range(g, i, step); });
}

int main()
{
    omp_set_dynamic(0);
    Instance g(std::cin);
    const auto exact = g.scan();
    std::vector<std::pair<Method, int>> methods;
    for (int count : {1, 2, 4})
        for (auto method : {Method::Scan, Method::Row, Method::Project})
            methods.emplace_back(method, count);
    std::mt19937 rng(31108);
    // Warm up all paths. Measure complete solves, including workspace allocation.
    const int batch = g.n >= 80 ? 8 : 32;
    for (int round = -3; round < 31; round++) {
        std::shuffle(methods.begin(), methods.end(), rng);
        for (auto [m, t] : methods) {
            Solution result;
            const auto start = Clock::now();
            for (int j = 0; j < batch; ++j) {
                result = execute(g, m, t);
                if (result.best.key() != exact.key() || result.workers != t)
                    throw std::logic_error("wrong assignment or team size");
            }
            const auto end = Clock::now();
            const auto ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
            auto [cost, x, y, z] = result.best;
            std::cout << round << ' ' << static_cast<int>(m) << ' ' << t << ' ' << ns << ' '
                      << batch << ' ' << cost << ' ' << x / g.k << ' ' << y << ' ' << z << ' '
                      << x % g.k << ' ' << result.rows << '\n';
        }
    }
}
