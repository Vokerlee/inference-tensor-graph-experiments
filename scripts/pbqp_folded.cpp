// Specialize the corrected triangular search for the eight coordinates
// settled at each vertex. Build as a single translation unit.
#include "pbqp_recombine.cpp"

namespace {

struct FoldedGuide : PrefixSquares {
    using PrefixSquares::PrefixSquares;

    // Expand only those products that involve the current alternative.
    // The correction minima from prepare() must remain unchanged.
    static Cost inner(const Axis& a, const Axis& b)
    {
        Cost sum = 0;
        for (int k = 0; k < Width; ++k)
            sum += a[k] * b[k];
        return sum;
    }

    void fold()
    {
        for (int i = 0; i < T; ++i) {
            for (int a = 0; a < L; ++a) {
                const Axis& v = vectors[i][a][i];
                linear[i][a] += inner(v, v) + 2 * inner(origin[i], v);
                for (int j = 0; j < i; ++j)
                    for (int b = 0; b < L; ++b)
                        pair[j][i][b][a] += 2 * inner(vectors[j][b][i], v);
            }
        }
    }

    void traverse(int i, Cost base, Cursor& cursor) const
    {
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
        // The extra terms can be negative. Only test the complete bound.
        base += inner(acc, acc);
        for (int a = 0; a < L; ++a) {
            if (!(active[i] & (1 << a)))
                continue;
            const Cost bound = base + extra[a];
            if (bound >= scale * cursor.best.cost)
                continue;
            cursor.x[i] = a;
            if (i + 1 == T)
                cursor.best.accept(cursor.x, bound / scale);
            else
                traverse(i + 1, bound, cursor);
        }
    }
};

} // namespace

extern "C" int solve_folded(const std::int64_t* tables, const std::int64_t* guides,
    std::int64_t* out, int rows, int threads, int folded)
{
    if (threads < 1 || threads > 4 || rows < 1 || rows > 4096)
        return 1;
    constexpr int stride = T * L + (T * (T - 1) / 2) * L * L;
    int bad = 0;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(| : bad)
    for (int r = 0; r < rows; ++r) {
        const auto* costs = tables + r * stride;
        const auto* guide = guides + r * PrefixSquares::Stride;
        if (*guide < 1 || *guide > 1048576) {
            bad = 1;
            continue;
        }
        Cost cap = 1000000000000000LL / (*guide);
        if (!std::all_of(costs, costs + stride, [cap](Cost w) { return w >= -cap && w <= cap; })) {
            bad = 1;
            continue;
        }
        Row row(costs, L);
        FoldedGuide solver(row);
        if (!solver.prepare(guide, true, 0)) {
            bad = 1;
            continue;
        }
        auto dest = out + r * 31;
        row.run(dest, 4);
        PrefixSquares::Cursor state{{}, row.best};
        if (folded) {
            solver.fold();
            solver.traverse(0, solver.initial, state);
        } else {
            solver.visit<false>(0, solver.initial, solver.origin, state, 0, nullptr);
        }
        if (state.best.cost != row.score(state.best.choice))
            bad = 1;
        dest[20] = state.best.cost;
        for (int i = 0; i < T; ++i)
            dest[21+i] = state.best.choice[i];
        dest[30] = state.nodes;
    }
    return bad;
}
