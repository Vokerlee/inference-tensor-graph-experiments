// Recombine nine feedback traversals, one alternative per physical tap.
// Each invocation operates on one real 64-channel decoder layer.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <omp.h>

namespace {

constexpr int L = 9, T = 9, Channels = 64;
using Cost = std::int64_t;
using Labels = std::array<int, T>;
using Site = std::array<Cost, L>;
using Fields = std::array<Site, T>;
using Interactions = std::array<std::array<std::array<Site, L>, T>, T>;
constexpr Cost Infinity = std::numeric_limits<Cost>::max();

struct Candidate {
    Labels choice{};
    Cost cost = Infinity;

    void accept(const Labels& values, Cost value)
    {
        if (value < cost) {
            cost = value;
            choice = values;
        }
    }
};

struct Row {
    Fields unary{};
    Interactions edge{};
    int count{};
    Candidate best{};
    std::int64_t nodes{};

    explicit Row(const Cost* input, int labels)
        : count(labels)
    {
        for (auto& site : unary) {
            std::copy_n(input, L, site.begin());
            input += L;
        }
        // Unordered pairs are serialized in increasing lexicographic order.
        for (int i = 0; i < T; ++i)
            for (int j = i + 1; j < T; ++j)
                for (auto& line : edge[i][j]) {
                    std::copy_n(input, L, line.begin());
                    input += L;
                }
    }

    Cost score(const Labels& x) const
    {
        Cost sum = 0;
        for (int i = 0; i < T; ++i) {
            sum += unary[i][x[i]];
            for (int j = i + 1; j < T; ++j)
                sum += edge[i][j][x[i]][x[j]];
        }
        return sum;
    }

    Candidate descend(Labels x) const
    {
        bool changed;
        do {
            changed = false;
            for (int i = 0; i < T; ++i) {
                Site current = unary[i];
                for (int j = 0; j < i; ++j)
                    for (int a = 0; a < count; ++a)
                        current[a] += edge[j][i][x[j]][a];
                for (int j = i + 1; j < T; ++j)
                    for (int a = 0; a < count; ++a)
                        current[a] += edge[i][j][a][x[j]];
                int k =
                    std::min_element(current.begin(), current.begin() + count) - current.begin();
                if (current[k] < current[x[i]]) {
                    x[i] = k;
                    changed = true;
                }
            }
        } while (changed);
        return {x, score(x)};
    }

    // Move row and column minima into endpoint costs. Residuals are nonnegative.
    void project()
    {
        for (int i = 0; i < T; ++i)
            for (int j = i + 1; j < T; ++j) {
                auto& e = edge[i][j];
                for (int a = 0; a < count; ++a) {
                    Cost m = *std::min_element(e[a].begin(), e[a].begin() + count);
                    unary[i][a] += m;
                    for (int b = 0; b < count; ++b)
                        e[a][b] -= m;
                }
                for (int b = 0; b < count; ++b) {
                    Cost m = Infinity;
                    for (int a = 0; a < count; ++a)
                        m = std::min(m, e[a][b]);
                    unary[j][b] += m;
                    for (int a = 0; a < count; ++a)
                        e[a][b] -= m;
                }
            }
    }

    void visit(int i, Cost fixed, const Fields& fields, Labels& x)
    {
        ++nodes;
        if (i == T - 1) {
            auto first = fields[i].begin();
            auto cheapest = std::min_element(first, first + count);
            x[i] = cheapest - first;
            best.accept(x, fixed + *cheapest);
            return;
        }
        Cost floor = fixed;
        for (int j = i + 1; j < T; ++j)
            floor += *std::min_element(fields[j].begin(), fields[j].begin() + count);
        for (int a = 0; a < count; ++a) {
            if (floor + fields[i][a] >= best.cost)
                continue;
            x[i] = a;
            Cost subtotal = fixed + fields[i][a];
            Cost bound = subtotal;
            Fields next;
            for (int j = i + 1; j < T; ++j) {
                Cost m = Infinity;
                for (int b = 0; b < count; ++b) {
                    next[j][b] = fields[j][b] + edge[i][j][a][b];
                    m = std::min(m, next[j][b]);
                }
                bound += m;
            }
            if (bound < best.cost)
                visit(i + 1, subtotal, next, x);
        }
    }

    void run(Cost* out)
    {
        Candidate intact, local;
        for (int a = 0; a < count; ++a) {
            Labels start;
            start.fill(a);
            intact.accept(start, score(start));
            Candidate solution = descend(start);
            local.accept(solution.choice, solution.cost);
        }
        best = local;
        project();
        Labels x{};
        visit(0, 0, unary, x);
        for (auto& s : {intact, local, best}) {
            *out++ = s.cost;
            for (int k : s.choice)
                *out++ = k;
        }
        *out = nodes;
    }
};

} // namespace

extern "C" void combine_orders(const std::int64_t* tables, std::int64_t* out, int labels,
    int threads)
{
    constexpr int stride = T * L + (T * (T - 1) / 2) * L * L;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int r = 0; r < Channels; ++r) {
        Row row(tables + r * stride, labels);
        row.run(out + r * (3 * (1 + T) + 1));
    }
}
