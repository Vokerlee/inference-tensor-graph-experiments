#pragma once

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
    TriangleMinimum scan(std::size_t start = 0, std::size_t step = 1) const
    {
        TriangleMinimum best;
        Table r(n);
        for (std::size_t a = start; a < n; a += step)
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
