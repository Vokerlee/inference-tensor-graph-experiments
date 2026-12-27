// Time the same four-domain PBQP from already materialized unary and edge costs.
#include <tensor_inference_engine/triangle_search.hpp>

#include <array>
#include <chrono>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>

using namespace tensor_inference_engine;
using Cost = TriangleCosts::Cost;
using Table = std::vector<Cost>;
using Clock = std::chrono::steady_clock;

struct Instance {
    std::size_t n, k; // domain sizes n,n,n,k
    std::array<Table, 4> unary;
    Table ab, ac, ad, bc, bd, cd;

    explicit Instance(std::istream& f)
    {
        f >> n >> k;
        if (!f || n == 0 || k == 0 || n > 256 || k > 256)
            throw std::invalid_argument("domain");
        auto read = [&](Table& v, std::size_t size) {
            v.resize(size);
            for (auto& value : v)
                if (!(f >> value) || value < -TriangleSearch::limit / 4 ||
                    value > TriangleSearch::limit / 4)
                    throw std::invalid_argument("cost");
        };
        for (unsigned i = 0; i < 4; i++)
            read(unary[i], i == 3 ? k : n);
        read(ab, n * n);
        read(ac, n * n);
        read(ad, n * k);
        read(bc, n * n);
        read(bd, n * k);
        read(cd, n * k);
    }

    // x=(a,d) is lexicographically ranked before b,c throughout.
    Cost prefix(std::size_t a, std::size_t d) const
    {
        return unary[0][a] + unary[3][d] + ad[a * k + d];
    }

    Cost left(std::size_t a, std::size_t d, std::size_t b) const
    {
        return unary[1][b] + ab[a * n + b] + bd[b * k + d];
    }

    Cost right(std::size_t a, std::size_t d, std::size_t c) const
    {
        return unary[2][c] + ac[a * n + c] + cd[c * k + d];
    }

    // Strong serial control. Hoist shared terms and use a vectorizable
    // innermost min reduction. No table of n^3*k complete scores is stored.
    TriangleMinimum scan() const
    {
        TriangleMinimum best;
        Table r(n);
        for (std::size_t a = 0; a < n; a++)
            for (std::size_t d = 0; d < k; d++) {
                for (std::size_t c = 0; c < n; c++)
                    r[c] = right(a, d, c);
                const auto p = prefix(a, d);
                for (std::size_t b = 0; b < n; b++) {
                    const auto base = p + left(a, d, b);
                    const auto* row = bc.data() + b * n;
                    auto v = std::numeric_limits<Cost>::max();
                    for (std::size_t c = 0; c < n; c++)
                        v = std::min(v, r[c] + row[c]);
                    if (base + v < best.cost) {
                        std::size_t c = 0;
                        while (r[c] + row[c] != v)
                            ++c;
                        best = {base + v, a * k + d, b, c};
                    }
                }
            }
        return best;
    }
};

struct Prepared {
    Table p, l, r;
    const Instance& g;

    explicit Prepared(const Instance& g)
        : p(g.n * g.k)
        , l(p.size() * g.n)
        , r(l.size())
        , g(g)
    {
        for (std::size_t x = 0; x < p.size(); x++) {
            const auto a = x / g.k, d = x % g.k;
            p[x] = g.prefix(a, d);
            for (std::size_t i = 0; i < g.n; i++) {
                l[x * g.n + i] = g.left(a, d, i);
                r[x * g.n + i] = g.right(a, d, i);
            }
        }
    }

    TriangleCosts tables() const { return {p, l, r, g.bc, g.n, g.n}; }
};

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
