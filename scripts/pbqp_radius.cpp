// Enumerate every 9^9 assignment of selected filter graphs. This audit
// uses only the integer tables and has no dependency on the optimizer.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace {
using Cost = std::int64_t;
constexpr int N = 9;
using Site = std::array<Cost, N>;
using Fields = std::array<Site, N>;

struct Scan {
    const Cost* local;
    Cost incumbent;
    Cost* output;
    std::array<std::array<const Cost*, N>, N> edge{};

    // The fields for unassigned vertices include the unaries and every
    // interaction with the prefix. Nothing is pruned, even at equal cost.
    void visit(int i, int changes, Cost word, Cost sum, const Fields& fields) const
    {
        if (i == N - 1) {
            for (int a = 0; a < N; ++a) {
                const Cost value = sum + fields[i][a];
                if (value >= incumbent)
                    continue;
                auto* slot = output + 3 * (changes + (a != local[i]));
                ++slot[0];
                if (value < slot[1]) {
                    slot[1] = value;
                    slot[2] = word * N + a;
                }
            }
            return;
        }
        Fields next;
        for (int a = 0; a < N; ++a) {
            for (int j = i + 1; j < N; ++j) {
                const Cost* costs = edge[i][j] + a * N;
                for (int b = 0; b < N; ++b)
                    next[j][b] = fields[j][b] + costs[b];
            }
            visit(i + 1, changes + (a != local[i]), word * N + a, sum + fields[i][a], next);
        }
    }

    void run(const Cost* tables)
    {
        Fields fields;
        for (auto& f : fields) {
            std::copy_n(tables, N, f.begin());
            tables += N;
        }
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                edge[i][j] = tables;
                tables += N * N;
            }
        }
        for (int i = 0; i <= N; ++i) {
            output[3 * i] = 0;
            output[3 * i + 1] = std::numeric_limits<Cost>::max();
            output[3 * i + 2] = -1;
        }
        visit(0, 0, 0, 0, fields);
    }
};
} // namespace

extern "C" int radii(const Cost* tables, const Cost* local, Cost* out, int count)
{
    if (count < 1 || count > 2112)
        return 1;
    constexpr int stride = N * N + N * (N - 1) / 2 * N * N;
    constexpr Cost limit = 1000000000000000LL;
    int bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(4) reduction(| : bad)
    for (int g = 0; g < count; ++g) {
        const auto* table = tables + g * stride;
        const auto* plan = local + g * (N + 1);
        if (!std::all_of(table, table + stride, [](Cost a) { return a >= -limit && a <= limit; })
            || !std::all_of(plan + 1, plan + 1 + N, [](Cost a) { return a >= 0 && a < N; })) {
            bad = 1;
            continue;
        }
        Scan scan{plan + 1, *plan, out + 3 * (N + 1) * g};
        scan.run(table);
    }
    return bad;
}
