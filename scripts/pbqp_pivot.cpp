// Compare vertex orders with identical incumbent costs and original tie order.
#include "pbqp_folded.cpp"
#include <atomic>

namespace {

struct Permuted : FoldedGuide {
    const Cost* order;
    Cost incumbent;

    Permuted(Row& row, const Cost* indices, Cost ceiling)
        : FoldedGuide(row), order(indices), incumbent(ceiling)
    {
    }

    template<bool Race>
    bool search(int i, Cost base, Cursor& cursor, const std::atomic<int>* winner) const
    {
        if constexpr (Race) {
            if ((cursor.nodes & 127) == 0 && winner->load(std::memory_order_relaxed) >= 0)
                return false;
        }
        ++cursor.nodes;
        Axis acc = origin[i];
        Site extra = linear[i];
        for (int j = 0; j < i; ++j) {
            int b = cursor.x[j];
            for (int k = 0; k < Width; ++k)
                acc[k] += vectors[j][b][i][k];
            for (int a = 0; a < L; ++a)
                extra[a] += pair[j][i][b][a];
        }
        base += inner(acc, acc);
        for (int a = 0; a < L; ++a) {
            if (!(active[i] & (1 << a)))
                continue;
            const Cost bound = base + extra[a];
            if (bound > scale * cursor.best.cost || bound == scale * incumbent)
                continue;
            cursor.x[i] = a;
            if (i + 1 < T) {
                if (!search<Race>(i + 1, bound, cursor, winner))
                    return false;
                continue;
            }
            Labels x{};
            for (int j = 0; j < T; ++j)
                x[order[j]] = cursor.x[j];
            if (bound < scale * cursor.best.cost || x < cursor.best.choice)
                cursor.best = {x, bound / scale};
        }
        return true;
    }
};

constexpr int GraphStride = T * L + (T * (T - 1) / 2) * L * L;

template<bool Race>
int solve_order(const Cost* data, const Cost* guide, const Cost* order, Cost* dest,
    std::atomic<int>* winner = nullptr, int lane = 0, Cost* visits = nullptr)
{
    int seen = 0;
    for (int i = 0; i < T; ++i)
        if (order[i] >= 0 && order[i] < T)
            seen |= 1 << order[i];
    if (seen != (1 << T)-1 || *guide < 1 || *guide > 1048576) {
        return 1;
    }
    Cost cap = 1000000000000000LL / (*guide);
    if (!std::all_of(data, data + GraphStride, [cap](Cost x) { return x >= -cap && x <= cap; })) {
        return 1;
    }
    Row original(data, L);
    original.run(dest, 4);
    Row row(data, L);
    for (int i = 0; i < T; ++i) {
        int u = order[i];
        row.unary[i] = original.unary[u];
        for (int j = i+1; j < T; ++j) {
            int v = order[j];
            if (u < v)
                row.edge[i][j] = original.edge[u][v];
            else
                for (int a = 0; a < L; ++a)
                    for (int b = 0; b < L; ++b)
                        row.edge[i][j][a][b] = original.edge[v][u][b][a];
        }
    }
    Permuted solver(row, order, original.best.cost);
    if (!solver.prepare(guide, true, 0)) {
        return 1;
    }
    solver.fold();
    PrefixSquares::Cursor state{{}, original.best};
    const bool finished = solver.search<Race>(0, solver.initial, state, winner);
    if constexpr (Race) {
        *visits = state.nodes;
        if (!finished)
            return 0;
    }
    if (state.best.cost != original.score(state.best.choice))
        return 1;
    dest[20] = state.best.cost;
    for (int i = 0; i < T; ++i)
        dest[21+i] = state.best.choice[i];
    dest[30] = state.nodes;
    if constexpr (Race) {
        // Only a completed proof can cancel other searches. The caller
        // reads its answer after the parallel region has joined.
        int none = -1;
        winner->compare_exchange_strong(none, lane, std::memory_order_relaxed);
    }
    return 0;
}

} // namespace

extern "C" int solve_pivot(const Cost* tables, const Cost* guides, const Cost* indices,
    Cost* out, int rows, int workers)
{
    if (workers < 1 || workers > 4 || rows < 1 || rows > 4096)
        return 1;
    int bad = 0;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(| : bad)
    for (int r = 0; r < rows; ++r)
        bad |= solve_order<false>(tables + r * GraphStride, guides + r * PrefixSquares::Stride,
            indices + r * T, out + r * 31);
    return bad;
}

// Each graph has independent ordered searches. Winner publication is
// per graph. A finished search for a different graph cannot cancel it.
extern "C" int race_pivot(const Cost* tables, const Cost* guides, const Cost* indices,
    Cost* out, Cost* visits, int rows, int lanes, int workers)
{
    if (workers < 1 || workers > 4 || rows < 1 || rows > 4096 || lanes < 1 || lanes > 4)
        return 1;
    std::vector<std::atomic<int>> winners(rows);
    for (auto& winner : winners)
        winner.store(-1, std::memory_order_relaxed);
    std::vector<Cost> scratch(rows * lanes * 31);
    int bad = 0;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(| : bad)
    for (int t = 0; t < rows * lanes; ++t) {
        int r = t / lanes;
        visits[t] = 0;
        if (winners[r].load(std::memory_order_relaxed) >= 0)
            continue;
        bad |= solve_order<true>(tables + r * GraphStride, guides + t * PrefixSquares::Stride,
            indices + t * T, scratch.data() + t * 31, &winners[r], t % lanes, visits + t);
    }
    for (int r = 0; r < rows; ++r) {
        int lane = winners[r].load(std::memory_order_relaxed);
        if (lane < 0)
            return 1;
        std::copy_n(scratch.data() + (r * lanes + lane) * 31, 31, out + r * 31);
    }
    return bad;
}
